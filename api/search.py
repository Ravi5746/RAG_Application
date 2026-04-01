from fastapi import APIRouter
from models.request import SearchRequest
from models.response import SearchResponse, ProductCard
from rag.retriever import search_by_text

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Direct vector search — no LLM call.
    Returns raw products ranked by similarity score.

    This is useful for:
    - Autocomplete in the frontend
    - Debugging: see what retrieval finds BEFORE generation
    - Understanding why the chatbot gave a certain answer

    Always test this endpoint first when debugging a bad chatbot response.
    If retrieval is wrong, generation will be wrong — fix retrieval first.
    """
    products = search_by_text(query=request.query, top_k=request.top_k)
    product_cards = [ProductCard(**p) for p in products]

    return SearchResponse(
        results=product_cards,
        query=request.query
    )