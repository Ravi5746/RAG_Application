from fastapi import APIRouter
from models.response import HealthResponse
from db.qdrant import qdrant_client, COLLECTION
import os
from groq import Groq

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """
    Check connectivity to every external service.
    Always build a health endpoint first — it saves hours of debugging.

    If /chat fails, check /health first.
    If Qdrant is red, retrieval won't work.
    If Groq is red, generation won't work.
    """
    # Check Qdrant
    try:
        info = qdrant_client.get_collection(COLLECTION)
        qdrant_status = f"ok — {info.points_count} products indexed"
    except Exception as e:
        qdrant_status = f"error — {str(e)}"

    # Check Groq (lightweight test — just verify API key works)
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5
        )
        groq_status = "ok"
    except Exception as e:
        groq_status = f"error — {str(e)}"

    overall = "healthy" if "error" not in qdrant_status and "error" not in groq_status else "degraded"

    return HealthResponse(
        status=overall,
        qdrant=qdrant_status,
        groq=groq_status
    )