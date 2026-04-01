import os
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME=os.getenv("EMBEDDING_MODEL","all-MiniLM-L6-v2")
embedder=SentenceTransformer(MODEL_NAME)

def embed_text(text:str)->list[float]:
    """
    Convert a string into a 384-dimensional vector.
    encode() returns a numpy array — convert to list for Qdrant.

    This is called for BOTH documents (at ingest time)
    and queries (at retrieval time).
    The same model must be used for both — if you embed documents
    with model A and queries with model B, similarity scores are meaningless.
    """
    vector=embedder.encode(text)
    return vector.tolist()
def     build_embedding_text(product : dict)->str:
     """
     Build the text that gets embedded for a product.

     DO NOT embed raw JSON. The model understands natural language,
     not key-value pairs. Write it like a description a human would read.

     This exact text is what gets compared to the user's query embedding.
     If a user asks "cheap wheat flour", this text should contain
     words that are semantically close to "cheap wheat flour".

     Phase 1: Simple concatenation.
     Phase 3+: You will sanitize more_details, handle Hindi synonyms, etc.
     """
     effective_price = product.get("effective_price", product["price"])

     return (
        f"Product: {product['name']} "
        f"Category: {product['category']} {product['subCategory']} "
        f"Price: {product['price']} rupees Effective Price: {effective_price} rupees "
        f"Unit: {product['unit']} "
        f"Stock: {product['stock']} units available "
        f"Description: {product.get('description', '')}"
    )
