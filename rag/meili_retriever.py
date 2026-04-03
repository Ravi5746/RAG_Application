import logging
from db.meilisearch import get_meili_index
from models.intent_output import IntentFilters

logger = logging.getLogger(__name__)


def build_meili_filter(filters: IntentFilters) -> str | None:
    """
    Convert IntentFilters into a Meilisearch filter string.

    Meilisearch filter syntax is SQL-like strings:
    "effective_price <= 300 AND category = 'Grocery'"

    The field must be in filterableAttributes (set up in init_meilisearch_index)
    or Meilisearch throws an error.
    """
    parts = []

    if filters.price_max is not None:
        parts.append(f"effective_price <= {filters.price_max}")

    if filters.price_min is not None:
        parts.append(f"effective_price >= {filters.price_min}")

    if filters.category:
        parts.append(f"category = '{filters.category}'")

    if filters.subCategory:
        parts.append(f"subCategory = '{filters.subCategory}'")

    if filters.in_stock_only:
        parts.append("stock >= 1")

    return " AND ".join(parts) if parts else None


def retrieve_keyword(
    query: str,
    top_k: int = 10,
    filters: IntentFilters = None
) -> list[dict]:
    """
    Keyword search via Meilisearch with optional filtering.

    showRankingScore=True is critical — without it we cannot normalize
    Meilisearch scores in fusion.py because we don't have the raw values.

    Why keyword search matters alongside semantic search:
    Semantic: "affordable wheat flour" → finds conceptually similar products
    Keyword: "Aashirvaad" → finds the exact brand name even if semantically
      similar products have different names

    Neither alone is complete. Together they cover both cases.
    """
    index = get_meili_index()
    meili_filter = build_meili_filter(filters) if filters else None

    search_params = {
        "limit": top_k,
        "showRankingScore": True,    # REQUIRED for fusion normalization
    }

    if meili_filter:
        search_params["filter"] = meili_filter

    try:
        results = index.search(query, search_params)
        hits = results["hits"]
    except Exception as e:
        logger.error(f"[Meilisearch] Search failed: {e}")
        return []

    products = []
    for hit in hits:
        product = dict(hit)
        # Store raw ranking score — fusion.py normalizes this to 0-1
        product["raw_ranking_score"] = hit.get("_rankingScore", 0.0)
        product["keyword_score"] = 0.0    # will be set after normalization
        product["semantic_score"] = 0.0   # will be filled by fusion.py
        products.append(product)

    logger.info(f"[Meilisearch] Retrieved {len(products)} products for query='{query[:50]}'")
    return products