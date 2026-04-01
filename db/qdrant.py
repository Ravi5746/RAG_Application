import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance,VectorParams,PayloadSchemaType
from dotenv import load_dotenv
load_dotenv()
QDRANT_URL=os.getenv("QDRANT_URL","http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "phase1_products")
qdrant_client=QdrantClient(url=QDRANT_URL)

def init_qdrant_collection():
    """
    Create the collection if it does not exist.
    Called once at FastAPI startup.
    size=384 matches all-MiniLM-L6-v2 output dimensions.
    COSINE distance is standard for semantic similarity.
    """
    # existing=[c.name for c in qdrant_client.get_collections()]
    if not qdrant_client.collection_exists(COLLECTION):  # ✅ replaces the broken get_collections() line
        qdrant_client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )
        print()
        print(f"[Qdrant] Collection '{COLLECTION}' created.")
    else:
        print(f"[Qdrant] Collection '{COLLECTION}' already exists.")

    qdrant_client.create_payload_index(
        collection_name=COLLECTION,
        field_name="effective_price",
        field_schema=PayloadSchemaType.FLOAT
    )
    qdrant_client.create_payload_index(
        collection_name=COLLECTION,
        field_name="stock",
        field_schema=PayloadSchemaType.INTEGER
    )
    qdrant_client.create_payload_index(
        collection_name=COLLECTION,
        field_name="category",
        field_schema=PayloadSchemaType.KEYWORD
    )
    qdrant_client.create_payload_index(
        collection_name=COLLECTION,
        field_name="subCategory",
        field_schema=PayloadSchemaType.KEYWORD
    )