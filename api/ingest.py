from fastapi import APIRouter
import hashlib
from models.request import ingestRequest
from models.response import IngestResponse
from rag.embedder import embed_text,build_embedding_text
from utils.price import compute_effective_price
from db.qdrant import qdrant_client,COLLECTION
from qdrant_client.models import PointStruct
router=APIRouter()
@router.post("/ingest",response_model=IngestResponse)
async def ingest_product(payload:ingestRequest):
    """
    Embed and store a single product in Qdrant.

    Steps:
    1. Compute effective_price from price + discount
    2. Build the embedding text (natural language description)
    3. Embed it into a 384-dim vector
    4. Upsert into Qdrant with all metadata as payload

    Why upsert and not insert?
    Upsert = insert if not exists, update if exists.
    If you ingest the same product_id twice, it updates rather than duplicates.
    In Phase 1 this is manual. In Phase 3+ you'll use uuid5 for deterministic IDs.

    The payload (metadata) stored alongside the vector is what gets returned
    at retrieval time. Store everything you'll need to display in the UI.
    """
    product_data=payload.model_dump()
    product_data["effective_price"] = compute_effective_price(
        payload.price, payload.discount
    )
    embedding_text=build_embedding_text(product_data)
    vector=embed_text(embedding_text)
    point=PointStruct(
            id = int(hashlib.sha256(payload.product_id.encode()).hexdigest(), 16) % (2**63),
            vector=vector,
            payload=product_data
    )
    qdrant_client.upsert(
        collection_name=COLLECTION,
        points=[point]
    )
    return IngestResponse(
        status="success",
        product_id=payload.product_id,
        message=f"product '{payload.name}' embedded and store"
    )

