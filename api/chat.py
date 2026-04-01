from fastapi import APIRouter
from models.request import ChatRequest
from models.response import ChatResponse, ProductCard
from rag.retriever import retrieve_products
from rag.genrator import genrate_answer
router=APIRouter()
@router.post("/chat",response_model=ChatResponse)
async def chat(request:ChatRequest):
    
    """
    The complete RAG loop in one endpoint:
    1. Retrieve: find top_k most similar products from Qdrant
    2. Generate: build prompt from products and call Groq

    This is the bare-bones version. Notice what is missing:
    - No guard (any question gets answered)
    - No intent detection (no query rewriting)
    - No caching (every request hits Groq)
    - No streaming (wait for full response)
    - No memory (no conversation history)

    Each missing piece is a failure mode you will discover by testing.
    Write them down. They become your Phase 2 todo list.
    
    """
    #  retrive 
    products=retrieve_products(query=request.query)

    # genrate

    answer=genrate_answer(query=request.query,products=products)


    # build resposnse
    products_card=[ProductCard(**p) for p in products]
    return ChatResponse(
        answer=answer,
        products=products_card,
        query=request.query
    )