from pydantic import BaseModel,Field
class ChatRequest(BaseModel):
    query:str=Field(...,min_length=1,max_length=500,description="user's question")
    top_k:int=Field(default=3,ge=1,le=10,description="no of product to retrive")
class IngestRequest(BaseModel):
    product_id: str
    name: str
    category: str
    subCategory: str
    price: float
    discount: float = 0.0
    unit: str
    stock: int
    description: str = ""
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    top_k: int = Field(default=5, ge=1, le=10)