from pydantic import BaseModel
from typing import Optional,Literal

class IntentFilters(BaseModel):
    """
    Structured filters extracted from the user query.
    All fields are optional — only populated when explicitly mentioned.
    """
    price_max: Optional[float] = None       # "under ₹300" → price_max=300
    price_min: Optional[float] = None       # "above ₹200" → price_min=200
    category: Optional[str] = None          # "dairy products" → category="Dairy"
    subCategory: Optional[str] = None       # "wheat flour" → subCategory="Flour"
    in_stock_only: Optional[bool] = None    # "available items" → in_stock_only=True

class IntentOutput(BaseModel):
    """
    Full structured output from the intent detection LLM call.
    Every field here drives a specific downstream behavior.
    """
    intent: Literal[
        "product_search",    # general search: "show me atta"
        "product_compare",   # comparison: "compare Amul and Mother Dairy milk"
        "product_details",   # specific product: "tell me about Aashirvaad atta"
        "out_of_scope"       # should not reach here if guard works — safety net
    ]
    rewritten_query: str    # cleaned query optimized for retrieval
    filters: IntentFilters  
        
