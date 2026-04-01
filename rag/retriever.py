from db.qdrant import qdrant_client,COLLECTION
from rag.embedder import embed_text

def retrieve_products(query:str,top_k:int=3)->list[dict]:
    """
    Core retrieval function.

    Steps:
    1. Embed the user query into a 384-dim vector
    2. Ask Qdrant to find the top_k most similar vectors
    3. Return their payloads (the product metadata we stored)

    The score returned is cosine similarity: 1.0 = identical, 0.0 = completely different.
    In practice, scores above 0.5 are a decent match.
    Scores below 0.3 mean the query and product are semantically very different.

    Print the scores while learning — it helpsM you understand
    what "similar" actually means in vector space.
    """
    query_vector=embed_text(query)
    result=qdrant_client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )
    products=[]
    for hit in result.points:
        product=hit.payload
        product["similarity_score"]=round(hit.score,4)
        products.append(product)
    return products
def search_by_text(query:str,top_k:int=5)->list[dict]:
    """
    Direct search endpoint — returns products without calling Groq.
    Used for autocomplete and /search API endpoint.
    Same as retrieve_products but with a higher default top_k
    and no score threshold filtering.
    """
    return retrieve_products(query, top_k=top_k)
        
