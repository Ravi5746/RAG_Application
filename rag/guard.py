import os
import json
import logging
from groq import Groq
from utils.sanitize import sanitize_query
from dotenv import load_dotenv

load_dotenv()

logger=logging.getLogger(__name__)
groq_client=Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL="llama-3.1-8b-instant"

OUT_OF_SCOPE_RESPONSE={
      "answer": (
        "I'm a shopping assistant — I can help you find products, "
        "check prices, compare items, or look at your cart. "
        "What are you looking for today?"
    ),
    "products": [],
    "followups": [
        "Show me atta options",
        "What cooking oils are available?",
        "Compare Amul and Mother Dairy milk"
    ],
    "intent": "out_of_scope",
    "cached": False
}

SYSTEM_PROMPT= """
You are a shopping assistant scope checker.

Your ONLY job is to decide if the user's query is related to:
- Searching or comparing products
- Asking about prices, stock, discounts, or product details  
- Cart or order related questions
- General grocery or e-commerce shopping questions

Reply with ONLY this exact JSON. No explanation. No preamble. No markdown.

If the query IS related to shopping:
{"in_scope": true}

If the query is NOT related to shopping (weather, news, coding, homework, general knowledge etc.):
{"in_scope": false}

"""

def check_scope(query:str,last_user_message:str="")->bool:
    """
    Returns True if the query is shopping-related, False otherwise.

    Why we pass last_user_message:
    If the user asked "show me atta" and then says "the cheaper one",
    the guard must know the previous message was about atta to correctly
    classify "the cheaper one" as in-scope.
    Without this, short follow-up messages get rejected as out-of-scope.

    Fail-open: if Groq call fails for any reason, return True.
    A false positive (letting a bad query through) is safer than
    a false negative (blocking a legitimate shopping query).
    """
    clean_query=sanitize_query(query)
    user_content = f"Previous message: {last_user_message}\nCurrent query: {clean_query}" \
        if last_user_message else f"Query: {clean_query}"
    try:
        response=groq_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role":"system","content":SYSTEM_PROMPT},
                {"role":"user","content":user_content}
            ],
            temperature=0,
            max_tokens=20
        )
        raw = response.choices[0].message.content.strip()

        raw = raw.replace("```json", "").replace("```", "").strip()

        parsed=json.loads(raw)
        result=parsed.get("in_scope","True")
        logger.info(f"[Guard] qyery='{clean_query[:50]}' in_scope={result} ")
        return bool(result)
    except json.JSONDecodeError:
         logger.warning(f"[Guard] JSON parse failed for query='{clean_query[:50]}'. Failing open.")
         return True
    except Exception as e:
        logger.warning(f"[Guard] Groq call failed: {e}.  Failing open.")
        return True

