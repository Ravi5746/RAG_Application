import logging
from fastapi import APIRouter, Query
from models.request import ChatRequest
from models.response import ChatResponse, ProductCard
from utils.sanitize import sanitize_query
from rag.guard import check_scope, OUT_OF_SCOPE_RESPONSE
from rag.intent import detect_intent
from rag.retriever import retrieve_products
from rag.meili_retriever import retrieve_keyword
from rag.fusion import fuse_results
from rag.generator import generate_answer
from rag.cache import get_cached_response, set_cached_response
from memory.simple_memory import load_history, save_history, get_last_user_message

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user_id: str = Query(default="anonymous")
):
    """
    Full Phase 2 pipeline:

    1. Sanitize input
    2. Load conversation memory (for follow-up context)
    3. Guard check (is this shopping-related?)
    4. Cache check (have we answered this before?)
    5. Intent detection + query rewriting + filter extraction
    6. Parallel retrieval: Qdrant (semantic) + Meilisearch (keyword)
    7. Hybrid fusion (normalize + combine + rank + top-5 cut)
    8. Generate answer with Groq
    9. Save to cache + save to memory

    The ORDER is critical:
    - Memory before guard: guard needs last user message
    - Guard before cache: no point caching out-of-scope rejections
    - Cache before intent: cache hit skips all LLM calls
    - Intent before retrieval: retrieval needs rewritten query + filters
    - Retrieval before generation: generation needs product context

    user_id is passed as a query parameter for Phase 2 simplicity.
    Phase 3 replaces this with JWT-based auth.
    """
    raw_query = request.query

    # Step 1: Sanitize
    clean_query = sanitize_query(raw_query)
    if not clean_query:
        return _build_response(
            answer="Please enter a valid question.",
            products=[],
            followups=["Show me atta options", "What dairy products do you have?"],
            query=raw_query,
            intent="unknown",
            cached=False
        )

    # Step 2: Load memory
    history = await load_history(user_id)
    last_user_msg = get_last_user_message(history)

    # Step 3: Guard check
    in_scope = check_scope(clean_query, last_user_message=last_user_msg)
    if not in_scope:
        logger.info(f"[Chat] Out-of-scope query rejected: '{clean_query[:50]}'")
        return ChatResponse(**{**OUT_OF_SCOPE_RESPONSE, "query": raw_query})

    # Step 4: Cache check
    cached = await get_cached_response(clean_query)
    if cached:
        cached["cached"] = True
        cached["query"] = raw_query
        return ChatResponse(**cached)

    # Step 5: Intent detection
    intent_result = detect_intent(clean_query)
    rewritten_query = intent_result.rewritten_query
    filters = intent_result.filters
    intent = intent_result.intent

    logger.info(
        f"[Chat] user={user_id} intent={intent} "
        f"rewritten='{rewritten_query[:50]}' "
        f"filters={filters.dict()}"
    )

    # Step 6: Parallel retrieval
    # In Phase 2 these run sequentially for simplicity.
    # Phase 3 replaces with asyncio.gather() for true parallelism.
    qdrant_results = retrieve_products(
        query=rewritten_query,
        top_k=10,
        filters=filters
    )
    meili_results = retrieve_keyword(
        query=rewritten_query,
        top_k=10,
        filters=filters
    )

    # Step 7: Hybrid fusion
    fused_products = fuse_results(
        qdrant_products=qdrant_results,
        meili_products=meili_results,
        filters=filters
    )

    # Step 8: Generate
    answer, followups = generate_answer(
        query=clean_query,
        products=fused_products,
        intent=intent,
        history=history
    )

    # Build product cards
    product_cards = []
    for p in fused_products:
        try:
            product_cards.append(ProductCard(**p))
        except Exception:
            continue

    # Step 9: Write to cache and memory
    response_data = {
        "answer":   answer,
        "products": [p.dict() for p in product_cards],
        "followups": followups,
        "intent":   intent,
        "cached":   False,
        "query":    raw_query
    }

    await set_cached_response(clean_query, response_data)
    await save_history(user_id, clean_query, answer, history)

    return ChatResponse(
        answer=answer,
        products=product_cards,
        followups=followups,
        intent=intent,
        cached=False,
        query=raw_query
    )


def _build_response(
    answer: str,
    products: list,
    followups: list,
    query: str,
    intent: str,
    cached: bool
) -> ChatResponse:
    return ChatResponse(
        answer=answer,
        products=products,
        followups=followups,
        intent=intent,
        cached=cached,
        query=query
    )