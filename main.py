import json
import logging
from fastapi import FastAPI
from dotenv import load_dotenv

from db.qdrant import init_qdrant_collection, qdrant_client, COLLECTION
from db.meilisearch import init_meilisearch_index, get_meili_index,is_meilisearch_available
from db.redis_client import ping_redis
from rag.embedder import embed_text, build_embedding_text
from utils.price import compute_effective_price
from qdrant_client.models import PointStruct

from api import chat, ingest, search, health

load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Phase 2 RAG — ShopVerse",
    description="Reliable RAG: guard + intent + hybrid retrieval + cache + memory.",
    version="2.0.0"
)

app.include_router(chat.router)
app.include_router(ingest.router)
app.include_router(search.router)
app.include_router(health.router)


@app.on_event("startup")
async def startup():
    print("[Startup] Initializing services...")

    # Qdrant
    init_qdrant_collection()

    # Meilisearch
    init_meilisearch_index()          # internal exception handling
    if is_meilisearch_available():
        print("[Startup] Meilisearch ready")
    else:
        print("[Startup] Meilisearch unavailable – keyword search disabled")


    # Redis
    redis_ok = await ping_redis()
    print(f"[Startup] Redis: {'ok' if redis_ok else 'UNREACHABLE — cache and memory disabled'}")

    # Seed products if Qdrant is empty
    collection_info = qdrant_client.get_collection(COLLECTION)
    if collection_info.points_count > 0:
        print(f"[Startup] Qdrant already has {collection_info.points_count} products. Skipping seed.")
        return

    print("[Startup] Seeding products from data/products.json...")
    with open("data/products.json", "r") as f:
        products = json.load(f)

    qdrant_points = []
    meili_docs = []

    for product in products:
        product["effective_price"] = compute_effective_price(
            product["price"], product.get("discount", 0)
        )
        embedding_text = build_embedding_text(product)
        vector = embed_text(embedding_text)

        qdrant_points.append(PointStruct(
            id=abs(hash(product["product_id"])) % (2**63),
            vector=vector,
            payload=product
        ))

        meili_docs.append({
            "product_id":      product["product_id"],
            "name":            product["name"],
            "category":        product["category"],
            "subCategory":     product["subCategory"],
            "price":           product["price"],
            "effective_price": product["effective_price"],
            "discount":        product.get("discount", 0),
            "unit":            product["unit"],
            "stock":           product["stock"],
            "description":     product.get("description", ""),
        })

    qdrant_client.upsert(collection_name=COLLECTION, points=qdrant_points)
    get_meili_index().add_documents(meili_docs, primary_key="product_id")

    print(f"[Startup] Seeded {len(products)} products into Qdrant and Meilisearch.")


@app.get("/")
async def root():
    return {
        "message": "Phase 2 RAG API is running",
        "endpoints": ["/chat", "/search", "/ingest", "/health", "/docs"],
        "phase": 2,
        "new_in_phase_2": [
            "Guard: out-of-scope rejection",
            "Intent detection + query rewriting",
            "Metadata filtering in Qdrant + Meilisearch",
            "Hybrid retrieval with score fusion",
            "Redis response cache",
            "Conversation memory (k=3 pairs)"
        ]
    }