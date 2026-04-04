import os
import json
import hashlib
import logging
from db.redis_client import redis_client

logger = logging.getLogger(__name__)

CACHE_TTL = int(os.getenv("CACHE_TTL", "1800"))


def _build_cache_key(query: str) -> str:
    """
    Deterministic cache key from the normalized query.

    Why normalize before hashing:
    "Show me ATTA" and "show me atta" are the same question.
    Without normalization they produce different hashes and neither
    benefits from the other's cache entry.

    Normalization: lowercase + strip whitespace.
    """
    normalized = query.lower().strip()
    query_hash = hashlib.sha256(normalized.encode()).hexdigest()
    return f"cache:product:{query_hash}"


async def get_cached_response(query: str) -> dict | None:
    """
    Returns the cached response dict if it exists, None otherwise.
    Called BEFORE any LLM or retrieval call in the pipeline.
    """
    key = _build_cache_key(query)
    try:
        cached = await redis_client.get(key)
        if cached:
            logger.info(f"[Cache] HIT for query='{query[:50]}'")
            return json.loads(cached)
        logger.info(f"[Cache] MISS for query='{query[:50]}'")
        return None
    except Exception as e:
        logger.warning(f"[Cache] Redis read failed: {e}. Proceeding without cache.")
        return None


async def set_cached_response(query: str, response: dict) -> None:
    """
    Store a response in Redis with TTL.
    Called AFTER generation in the pipeline.

    Why TTL=1800 (30 minutes):
    - Short enough that price/stock changes are reflected reasonably soon
    - Long enough to absorb repeated queries during a session
    - Must match the memory TTL (GAP-1 from ShopVerse doc)
    """
    key = _build_cache_key(query)
    try:
        await redis_client.setex(
            key,
            CACHE_TTL,
            json.dumps(response)
        )
        logger.info(f"[Cache] SET for query='{query[:50]}' TTL={CACHE_TTL}s")
    except Exception as e:
        logger.warning(f"[Cache] Redis write failed: {e}. Response not cached.")