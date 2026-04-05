import os
import logging
import meilisearch
from meilisearch.errors import MeilisearchCommunicationError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

MEILI_URL = os.getenv("MEILISEARCH_URL", "http://localhost:7700")
MEILI_KEY = os.getenv("MEILISEARCH_API_KEY", "masterKey")
MEILI_INDEX = os.getenv("MEILISEARCH_INDEX", "phase2_products")

meili_client = None
_available = False


def get_meili_index():
    """Returns the Meilisearch index object if available, else None."""
    if _available and meili_client:
        return meili_client.index(MEILI_INDEX)
    return None


def is_meilisearch_available() -> bool:
    """Returns True if Meilisearch is connected and ready."""
    return _available


def init_meilisearch_index():
    """
    Create the index and configure it for product search.
    Called once at FastAPI startup. If Meilisearch is unreachable,
    sets _available = False and logs a warning – does NOT crash.
    """
    global meili_client, _available

    try:
        # Attempt to create client and ping health
        meili_client = meilisearch.Client(MEILI_URL, MEILI_KEY)
        meili_client.health()  # raises if unreachable
        _available = True
        logger.info("Meilisearch connected successfully")
    except (MeilisearchCommunicationError, ConnectionError, Exception) as e:
        _available = False
        meili_client = None
        logger.warning(f"Meilisearch unavailable: {e}. Keyword search disabled.")
        return  # Do nothing further

    # If we reach here, Meilisearch is available – configure index
    try:
        # ✅ Correct way: get_indexes() returns a dict with key "results"
        indexes_response = meili_client.get_indexes()
        existing_indexes = [idx.uid for idx in indexes_response.get('results', [])]

        if MEILI_INDEX not in existing_indexes:
            meili_client.create_index(MEILI_INDEX, {"primaryKey": "product_id"})
            logger.info(f"Meilisearch index '{MEILI_INDEX}' created")
        else:
            logger.info(f"Meilisearch index '{MEILI_INDEX}' already exists")

        index = get_meili_index()
        if index:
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
            logger.info("Meilisearch index settings updated")
    except Exception as e:
        logger.error(f"Failed to configure Meilisearch index: {e}")
        # Keep _available = True but index may be misconfigured – proceed anyway


def ping_meilisearch() -> bool:
    """Health check — returns True if Meilisearch is reachable."""
    if not _available:
        return False
    try:
        meili_client.health()
        return True
    except Exception:
        return False