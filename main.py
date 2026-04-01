import json
from fastapi import FastAPI
from dotenv import load_dotenv

from db.qdrant import init_qdrant_collection, qdrant_client, COLLECTION
from rag.embedder import embed_text, build_embedding_text
from utils.price import compute_effective_price
from qdrant_client.models import PointStruct

from api import chat, ingest, search, health

load_dotenv()

app = FastAPI(
    title="Phase 1 RAG — ShopVerse",
    description="Bare-bones RAG pipeline. No LangChain. Pure Python.",
    version="1.0.0"
)

# Wire all routers
app.include_router(chat.router)
app.include_router(ingest.router)
app.include_router(search.router)
app.include_router(health.router)


@app.on_event("startup")
async def startup():
    """
    Runs once when  FastAPI starts.
    1. Create Qdrant collection if it doesn't exist
    2. Seed the 10 products from products.json if collection is empty
    """
    print("[Startup] Initializing Qdrant collection...")
    init_qdrant_collection()

    # Check if already seeded
    collection_info = qdrant_client.get_collection(COLLECTION)

    if collection_info.points_count > 0:
        print(f"[Startup] Collection already has {collection_info.points_count} products. Skipping seed.")
        return

    # Seed products from JSON
    print("[Startup] Seeding products from data/products.json...")
    with open("data/products.json", "r") as f:
        products = json.load(f)

    points = []
    for product in products:
        product["effective_price"] = compute_effective_price(
            product["price"], product.get("discount", 0)
        )
        embedding_text = build_embedding_text(product)
        vector = embed_text(embedding_text)

        point = PointStruct(
            id=abs(hash(product["product_id"])) % (2**63),
            vector=vector,
            payload=product
        )
        points.append(point)

    qdrant_client.upsert(collection_name=COLLECTION, points=points)
    print(f"[Startup] Seeded {len(points)} products successfully.")


@app.get("/")
async def root():
    return {
        "message": "Phase 1 RAG API is running",
        "endpoints": ["/chat", "/search", "/ingest", "/health", "/docs"]
    }