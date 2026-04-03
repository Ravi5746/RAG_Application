import logging
from db.qdrant import qdrant_client, COLLECTION
from rag.embedder import embed_text
from models.intent_output import IntentFilters
from qdrant_client.models import Filter, FieldCondition, Range, MatchValue

logger = logging.getLogger(__name__)


def build_qdrant_filter(filters: IntentFilters) -> Filter | None:
    """
    Convert our IntentFilters Pydantic model into a Qdrant Filter object.

    Qdrant filters work like SQL WHERE clauses but for vector search.
    You can combine semantic similarity with hard constraints:
      "find semantically similar products AND effective_price <= 200"

    This is what Phase 1 was missing — price filters were in the query
    string but Qdrant ignored them because it only sees vectors.
    Now the price constraint is enforced at the database level.
    """
    conditions = []

    if filters.price_max is not None:
        conditions.append(
            FieldCondition(
                key="effective_price",
                range=Range(lte=filters.price_max)
            )
        )

    if filters.price_min is not None:
        conditions.append(
            FieldCondition(
                key="effective_price",
                range=Range(gte=filters.price_min)
            )
        )

    if filters.category:
        conditions.append(
            FieldCondition(
                key="category",
                match=MatchValue(value=filters.category)
            )
        )

    if filters.subCategory:
        conditions.append(
            FieldCondition(
                key="subCategory",
                match=MatchValue(value=filters.subCategory)
            )
        )

    if filters.in_stock_only:
        conditions.append(
            FieldCondition(
                key="stock",
                range=Range(gte=1)
            )
        )

    if not conditions:
        return None

    return Filter(must=conditions)


def retrieve_products(
    query: str,
    top_k: int = 10,
    filters: IntentFilters = None
) -> list[dict]:
    """
    Semantic retrieval from Qdrant with optional metadata filtering.

    top_k is now 10 by default (was 3 in Phase 1) because fusion.py
    will cut to top 5 after combining with Meilisearch results.
    You need more candidates going in to get better results coming out.

    The filter is applied server-side in Qdrant — only vectors that
    match the filter are candidates for similarity scoring.
    This is fundamentally different from post-filtering — you get
    top_k results that ALL satisfy the constraints.
    """
    query_vector = embed_text(query)
    qdrant_filter = build_qdrant_filter(filters) if filters else None

    search_params = {
        "collection_name": COLLECTION,
        "query_vector": query_vector,
        "limit": top_k,
        "with_payload": True,
        "with_vectors": False,
    }

    if qdrant_filter:
        search_params["query_filter"] = qdrant_filter

    try:
        results = qdrant_client.query_points(**search_params)
    except Exception as e:
        logger.error(f"[Qdrant] Search failed: {e}")
        return []

    products = []
    for hit in results:
        product = dict(hit.payload)
        product["semantic_score"] = round(hit.score, 4)
        product["keyword_score"] = 0.0   # will be filled by fusion.py
        products.append(product)

    logger.info(f"[Qdrant] Retrieved {len(products)} products for query='{query[:50]}'")
    return products


def search_by_text(query: str, top_k: int = 5) -> list[dict]:
    """Direct search for /search endpoint — unchanged behavior from Phase 1."""
    return retrieve_products(query=query, top_k=top_k)