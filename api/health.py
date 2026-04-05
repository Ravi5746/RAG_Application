from fastapi import APIRouter
from models.response import HealthResponse
from db.qdrant import qdrant_client, COLLECTION
from db.redis_client import ping_redis
from db.meilisearch import ping_meilisearch, get_meili_index
import os
from groq import Groq

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """
    Phase 2 health checks all four services:
    Qdrant, Meilisearch, Redis, Groq.

    If any service is red, you know exactly which pipeline step will fail
    before you see a user-facing error.
    """
    # Qdrant
    try:
        info = qdrant_client.get_collection(COLLECTION)
        qdrant_status = f"ok — {info.points_count} products indexed"
    except Exception as e:
        qdrant_status = f"error — {e}"

    # Meilisearch
    try:
        ok = ping_meilisearch()
        if ok:
            index = get_meili_index()
            stats = index.get_stats()
            meili_status = f"ok — {stats.number_of_documents} products indexed"
        else:
            meili_status = "error — unreachable"
    except Exception as e:
        meili_status = f"error — {e}"

    # Redis
    try:
        ok = await ping_redis()
        redis_status = "ok" if ok else "error — ping failed"
    except Exception as e:
        redis_status = f"error — {e}"

    # Groq
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5
        )
        groq_status = "ok"
    except Exception as e:
        groq_status = f"error — {e}"

    all_ok = all(
        "error" not in s
        for s in [qdrant_status, meili_status, redis_status, groq_status]
    )

    return HealthResponse(
        status="healthy" if all_ok else "degraded",
        qdrant=qdrant_status,
        groq=groq_status,
        redis=redis_status,
        meilisearch=meili_status
    )