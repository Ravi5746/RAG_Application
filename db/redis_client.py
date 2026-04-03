import os
import redis.asyncio as aioredis
from dotenv import load_dotenv
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

redis_client=aioredis.from_url(
    REDIS_URL,
    encoding="utf-8",
    decode_responses=True  
)

async def ping_redis()->bool:
    """Health check — returns True if Redis is reachable."""
    try:
      return await redis_client.ping()
    except Exception:
      return False

