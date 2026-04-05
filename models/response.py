from pydantic import BaseModel
from typing import Optional


class ProductCard(BaseModel):
    product_id: str
    name: str
    category: str
    subCategory: str
    price: float
    effective_price: float
    discount: float = 0.0
    unit: str
    stock: int
    similarity_score: float = 0.0
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    fusion_score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    products: list[ProductCard]
    followups: list[str] = []
    intent: str = "product_search"
    cached: bool = False
    query: str


class SearchResponse(BaseModel):
    results: list[ProductCard]
    query: str


class IngestResponse(BaseModel):
    status: str
    product_id: str
    message: str


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    groq: str
    redis: str = "not checked"
    meilisearch: str = "not checked"