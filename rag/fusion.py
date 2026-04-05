import logging
from models.intent_output import IntentFilters

logger = logging.getLogger(__name__)

SEMANTIC_WEIGHT = 0.6
KEYWORD_WEIGHT  = 0.3
STOCK_WEIGHT    = 0.1

TOP_K_FINAL = 5


def normalize_scores(products: list[dict], source_field: str, target_field: str) -> list[dict]:
    """
    Min-max normalize scores from source_field and write to target_field.

    FIX 1 — source and target are now separate fields.
    Previously the function overwrote the raw score in place, making
    the original value invisible during debugging.
    Now source_field (e.g. "raw_ranking_score", "semantic_score") is
    read but never modified. target_field (e.g. "normalized_keyword_score",
    "normalized_semantic_score") receives the normalized value.
    You can always inspect both the raw and normalized score.

    FIX 2 — zero-score edge case.
    Previously: if max_s == min_s → set all to 1.0
    Problem: if showRankingScore silently fails and all raw scores are 0.0,
    every product gets keyword_score=1.0, which is completely fabricated.
    Fix: if max_s == 0 (all scores are zero), write 0.0 — not 1.0.
    Only write 1.0 when max_s == min_s but max_s > 0 (all scores identical
    but genuinely non-zero — a real tie, not a failure).
    """
    scores = [p.get(source_field, 0.0) for p in products]

    if not scores:
        return products

    min_s = min(scores)
    max_s = max(scores)

    for p in products:
        raw = p.get(source_field, 0.0)

        if max_s == min_s:
            # FIX 2: genuine tie at non-zero → 1.0, all-zero failure → 0.0
            p[target_field] = 1.0 if max_s > 0 else 0.0
        else:
            p[target_field] = round((raw - min_s) / (max_s - min_s), 4)

    return products


def fuse_results(
    qdrant_products: list[dict],
    meili_products: list[dict],
    filters: IntentFilters = None
) -> list[dict]:
    """
    Combine Qdrant and Meilisearch results into a single ranked list.

    THE KEY FIX — normalize BOTH score sources before applying weights.

    Before this fix:
      - Meilisearch scores were normalized → always span 0.0 to 1.0
      - Qdrant scores were used raw        → typically cluster at 0.65–0.90
      - Result: weights 0.6/0.3 did not reflect true balance because
        the inputs were on incomparable scales

    After this fix:
      - Both sources are normalized independently → each spans 0.0 to 1.0
      - The best Qdrant result always gets normalized_semantic_score=1.0
      - The best Meilisearch result always gets normalized_keyword_score=1.0
      - Now 0.6 and 0.3 mean exactly what they say
    """

    # Step 1a — normalize Meilisearch raw_ranking_score
    # Reads: raw_ranking_score (set by meili_retriever.py)
    # Writes: normalized_keyword_score (new field, original untouched)
    meili_products = normalize_scores(
        meili_products,
        source_field="raw_ranking_score",
        target_field="normalized_keyword_score"
    )

    # Step 1b — normalize Qdrant semantic_score  ← THIS IS THE FIX
    # Reads: semantic_score (set by retriever.py as hit.score)
    # Writes: normalized_semantic_score (new field, original untouched)
    # Why normalize Qdrant?
    # Cosine similarity from Qdrant for shopping queries typically
    # clusters between 0.65 and 0.90 — never touching 0.0 or 1.0.
    # Without normalization, the 0.6 weight is applied to a compressed
    # range while Meilisearch's 0.3 weight is applied to a full 0–1 range.
    # The weights become meaningless. Normalizing both sources first
    # makes the weights behave as designed.
    qdrant_products = normalize_scores(
        qdrant_products,
        source_field="semantic_score",
        target_field="normalized_semantic_score"
    )

    # Step 2 — build merged dict keyed by product_id (deduplication)
    merged: dict[str, dict] = {}

    for product in qdrant_products:
        pid = product.get("product_id")
        if not pid:
            continue
        merged[pid] = {
            **product,
            # Store both raw and normalized — raw is useful for logging
            "normalized_semantic_score": product.get("normalized_semantic_score", 0.0),
            "normalized_keyword_score": 0.0,
        }

    for product in meili_products:
        pid = product.get("product_id")
        if not pid:
            continue
        nks = product.get("normalized_keyword_score", 0.0)
        if pid in merged:
            merged[pid]["normalized_keyword_score"] = nks
        else:
            merged[pid] = {
                **product,
                "normalized_semantic_score": 0.0,
                "normalized_keyword_score": nks,
            }

    # Step 3 — price filter (safety net after Qdrant + Meilisearch filters)
    price_max = filters.price_max if filters else None
    price_min = filters.price_min if filters else None

    results = []
    for pid, data in merged.items():
        effective = data.get("effective_price", data.get("price", 0))

        if price_max and effective > price_max:
            continue
        if price_min and effective < price_min:
            continue

        # Step 4 — fusion score using NORMALIZED scores on both sides
        stock = data.get("stock", 0)
        stock_norm = min(stock, 100) / 100.0

        data["fusion_score"] = round(
            data["normalized_semantic_score"] * SEMANTIC_WEIGHT
            + data["normalized_keyword_score"] * KEYWORD_WEIGHT
            + stock_norm                        * STOCK_WEIGHT,
            4
        )

        # Write normalized scores back to the fields ProductCard reads
        data["keyword_score"] = data.get("normalized_keyword_score", 0.0)
        data["semantic_score"] = data.get("normalized_semantic_score", 0.0)

        # Log all score components for debugging during development
        logger.debug(
            f"[Fusion] pid={pid} "
            f"sem_raw={data.get('semantic_score', 0):.3f} "
            f"sem_norm={data['normalized_semantic_score']:.3f} "
            f"kw_raw={data.get('raw_ranking_score', 0):.3f} "
            f"kw_norm={data['normalized_keyword_score']:.3f} "
            f"stock={stock} fusion={data['fusion_score']:.4f}"
        )

        results.append(data)

    # Step 5 — sort descending and hard-cut to top 5
    results.sort(key=lambda x: x["fusion_score"], reverse=True)
    final = results[:TOP_K_FINAL]

    logger.info(
        f"[Fusion] qdrant={len(qdrant_products)} meili={len(meili_products)} "
        f"merged={len(merged)} after_filter={len(results)} final={len(final)}"
    )
    return final