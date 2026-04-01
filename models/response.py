from pydantic import BaseModel


class ProductCard(BaseModel):
    product_id: str
    name: str
    category: str
    subCategory: str
    price: float
    effective_price: float
    discount: float
    unit: str
    stock: int
    similarity_score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    products: list[ProductCard]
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