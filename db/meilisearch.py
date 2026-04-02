import os
import meilisearch
from dotenv import load_dotenv

load_dotenv()


MEILI_URL = os.getenv("MEILISEARCH_URL", "http://localhost:7700")
MEILI_KEY = os.getenv("MEILISEARCH_API_KEY", "masterKey")
MEILI_INDEX = os.getenv("MEILISEARCH_INDEX", "phase2_products")

meili_client=meilisearch.Client(MEILI_URL,MEILI_KEY)



def get_meili_index():
    """Returns the Meilisearch index object. Reused across all requests."""
    return meili_client.index(MEILI_INDEX)


def init_meilisearch_index():
    """
    Create the index and configure it for product search.
    Called once at FastAPI startup.

    searchableAttributes: which fields Meilisearch looks through.
      Order matters — fields listed first are ranked higher.

    filterableAttributes: fields you can use in filter expressions
      like "price < 300 AND category = Grocery".

    sortableAttributes: fields you can sort results by.

    synonyms: this is what Phase 1 was missing. When a user types
      "atta", Meilisearch also searches for "aata", "flour", "wheat flour".
      Without synonyms, "chawal" returns zero results even though
      you have "rice" in the catalog.
    """
    existig=[idx.uid for idx in meili_client.get_indexes().results]
    if MEILI_INDEX not in existig:
      meili_client.create_index(MEILI_INDEX,{"primaryKey":"product_id"})
      print(f"[meilisearch] index '{MEILI_INDEX}' created")
    else:
       print(f"[meiliSearch] index '{MEILI_INDEX}' already exists")
       
    index= get_meili_index()
    index.update_settings({
        "searchableAttributes": [
            "name",
            "subCategory",
            "category",
            "description"
        ],
        "filterableAttributes": [
            "price",
            "effective_price",
            "stock",
            "category",
            "subCategory",
            "discount"
        ],
        "sortableAttributes": [
            "price",
            "effective_price",
            "stock"
        ],
        "synonyms": {
            "atta":    ["aata", "flour", "wheat flour"],
            "aata":    ["atta", "flour", "wheat flour"],
            "chawal":  ["rice", "basmati"],
            "rice":    ["chawal", "basmati"],
            "doodh":   ["milk"],
            "milk":    ["doodh"],
            "tel":     ["oil", "cooking oil"],
            "oil":     ["tel", "cooking oil"],
            "cheeni":  ["sugar"],
            "sugar":   ["cheeni"],
            "namak":   ["salt"],
            "salt":    ["namak"],
            "makhan":  ["butter"],
            "butter":  ["makhan"]
        }
    })
    
def ping_meilisearch() -> bool:
    """Health check — returns True if Meilisearch is reachable."""
    try:
        meili_client.health()
        return True
    except Exception:
        return False