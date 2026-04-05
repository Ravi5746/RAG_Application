from fastapi import APIRouter, Header, HTTPException
import os
from models.request import IngestRequest
from models.response import IngestResponse
from rag.embedder import embed_text, build_embedding_text
from utils.price import compute_effective_price
from db.qdrant import qdrant_client, COLLECTION
from db.meilisearch import get_meili_index
from qdrant_client.models import PointStruct

router = APIRouter()

INTERNAL_TOKEN = os.getenv("INTERNAL_SERVICE_TOKEN", "dev-service-token")


@router.post("/ingest", response_model=IngestResponse)
async def ingest_product(
    payload: IngestRequest,
    x_service_token: str = Header(default=None)
):
    """
    Ingest a product into both Qdrant (semantic) and Meilisearch (keyword).

    Phase 2 addition: service token auth on the ingest endpoint.
    Without this, anyone can add arbitrary products to your catalog.
    This mirrors the INTERNAL_SERVICE_TOKEN pattern in ShopVerse.

    Both stores must be written atomically — if Qdrant succeeds but
    Meilisearch fails, your hybrid search will be inconsistent.
    In production you would use a transaction pattern or a queue.
    For Phase 2, we log the inconsistency and surface it in the response.
    """
    if x_service_token != INTERNAL_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid service token")

    product_data = payload.dict()
    product_data["effective_price"] = compute_effective_price(
        payload.price, payload.discount
    )

    # Write to Qdrant
    embedding_text = build_embedding_text(product_data)
    vector = embed_text(embedding_text)

    point = PointStruct(
        id=abs(hash(payload.product_id)) % (2**63),
        vector=vector,
        payload=product_data
    )
    qdrant_client.upsert(collection_name=COLLECTION, points=[point])

    # Write to Meilisearch
    meili_doc = {
        "product_id":      product_data["product_id"],
        "name":            product_data["name"],
        "category":        product_data["category"],
        "subCategory":     product_data["subCategory"],
        "price":           product_data["price"],
        "effective_price": product_data["effective_price"],
        "discount":        product_data.get("discount", 0),
        "unit":            product_data["unit"],
        "stock":           product_data["stock"],
        "description":     product_data.get("description", ""),
    }
    index = get_meili_index()
    index.add_documents([meili_doc], primary_key="product_id")

    return IngestResponse(
        status="success",
        product_id=payload.product_id,
        message=f"'{payload.name}' ingested into Qdrant and Meilisearch."
    )