import os
import json
import logging
from groq import Groq
from pydantic import ValidationError
from models.intent_output import IntentOutput, IntentFilters
from utils.sanitize import sanitize_query
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a shopping assistant intent detector for a grocery e-commerce app.

Extract the intent and filters from the user's query. Rewrite the query for better product search.

Reply with ONLY this exact JSON. No explanation. No preamble. No markdown fences.

{
  "intent": "<product_search | product_compare | product_details>",
  "rewritten_query": "<query rewritten for semantic search, in English>",
  "filters": {
    "price_max": <number or null>,
    "price_min": <number or null>,
    "category": "<Grocery | Dairy | null>",
    "subCategory": "<Flour | Milk | Rice | Butter | Cooking Oil | Salt | null>",
    "in_stock_only": <true | false | null>
  }
}

Rules:
- rewritten_query must be in English even if user wrote in Hindi
- rewritten_query should expand short queries: "cheap atta" → "affordable whole wheat flour"
- Extract price_max from phrases like "under ₹300", "below 300", "less than 300 rupees"
- Extract price_min from phrases like "above ₹200", "more than 200"
- Set category to "Grocery" for flour, rice, oil, salt. Set to "Dairy" for milk, butter.
- Set in_stock_only to true only if user explicitly asks for available/in-stock items
- Default all filter fields to null if not mentioned"""


def detect_intent(query: str) -> IntentOutput:
    """
    Detect intent, rewrite query for retrieval, and extract structured filters.

    Why query rewriting matters:
    User says: "cheap atta under 200"
    Without rewriting: Qdrant searches for "cheap atta under 200" — the word
      "under 200" is noise for semantic search.
    With rewriting: Qdrant searches for "affordable whole wheat flour" —
      semantically richer, finds better matches.
    The price filter "under 200" is extracted separately and applied in Qdrant.

    Fail behavior:
    If Groq returns malformed JSON or validation fails, we fall back to
    a basic product_search with the original query and no filters.
    Never let intent detection failure block the user's search entirely.
    """
    clean_query = sanitize_query(query)

    try:
        response = groq_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Query: {clean_query}"}
            ],
            temperature=0,
            max_tokens=300,
        )

        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()

        data = json.loads(raw)
        result = IntentOutput(**data)

        logger.info(
            f"[Intent] query='{clean_query[:50]}' "
            f"intent={result.intent} "
            f"rewritten='{result.rewritten_query[:50]}' "
            f"filters={result.filters.dict()}"
        )
        return result

    except json.JSONDecodeError:
        logger.warning(f"[Intent] JSON parse failed. Falling back to product_search.")
        return _fallback_intent(clean_query)

    except ValidationError as e:
        logger.warning(f"[Intent] Pydantic validation failed: {e}. Falling back.")
        return _fallback_intent(clean_query)

    except Exception as e:
        logger.warning(f"[Intent] Groq call failed: {e}. Falling back.")
        return _fallback_intent(clean_query)


def _fallback_intent(query: str) -> IntentOutput:
    """
    Safe fallback when intent detection fails entirely.
    Returns a basic product_search with no filters and the raw query.
    This guarantees the user always gets some result.
    """
    return IntentOutput(
        intent="product_search",
        rewritten_query=query,
        filters=IntentFilters()
    )