import os
import json
import logging
from db.redis_client import redis_client

logger = logging.getLogger(__name__)

MEMORY_TTL = int(os.getenv("MEMORY_TTL", "1800"))
MEMORY_WINDOW = 3    # keep last 3 user+assistant pairs = 6 messages total


def _memory_key(user_id: str) -> str:
    return f"memory:{user_id}"


async def load_history(user_id: str) -> list[dict]:
    """
    Load conversation history for a user from Redis.

    Returns a list of message dicts:
    [
      {"role": "user",      "content": "show me atta options"},
      {"role": "assistant", "content": "Here are the best atta options..."},
      {"role": "user",      "content": "the cheaper one"},
      ...
    ]

    Only the last MEMORY_WINDOW pairs (6 messages) are kept.
    Older messages are sliced off — the window slides forward.

    Why k=3 pairs (6 messages):
    - Too few: bot forgets context quickly
    - Too many: prompt gets too long, token cost rises, older context
      confuses rather than helps
    - 3 pairs is enough for "the cheaper one" style follow-ups
    """
    key = _memory_key(user_id)
    try:
        raw = await redis_client.get(key)
        if not raw:
            return []
        history = json.loads(raw)
        # Keep only last MEMORY_WINDOW pairs
        # Each pair = 1 user message + 1 assistant message = 2 items
        max_messages = MEMORY_WINDOW * 2
        return history[-max_messages:]
    except Exception as e:
        logger.warning(f"[Memory] Load failed for user={user_id}: {e}")
        return []


async def save_history(
    user_id: str,
    query: str,
    answer: str,
    existing_history: list[dict]
) -> None:
    """
    Append the new exchange to history and save back to Redis.

    Always refresh TTL on every save — the window resets each time
    the user sends a message, not on a fixed timer.
    This means an active conversation never expires mid-session.
    """
    key = _memory_key(user_id)
    updated = existing_history + [
        {"role": "user",      "content": query},
        {"role": "assistant", "content": answer},
    ]
    # Enforce window size
    max_messages = MEMORY_WINDOW * 2
    updated = updated[-max_messages:]

    try:
        await redis_client.setex(key, MEMORY_TTL, json.dumps(updated))
        logger.info(f"[Memory] Saved for user={user_id} history_len={len(updated)}")
    except Exception as e:
        logger.warning(f"[Memory] Save failed for user={user_id}: {e}")


def get_last_user_message(history: list[dict]) -> str:
    """
    Extract the most recent user message from history.
    Used by the guard to understand follow-up context.

    Example:
    history = [
      {"role": "user", "content": "show me atta"},
      {"role": "assistant", "content": "Here are atta options..."}
    ]
    Returns: "show me atta"

    The guard then knows "the cheaper one" refers to atta.
    """
    user_messages = [m["content"] for m in history if m["role"] == "user"]
    return user_messages[-1] if user_messages else ""


def format_history_for_prompt(history: list[dict]) -> str:
    """
    Format conversation history as a readable string for the generation prompt.

    The generation LLM needs to see prior exchanges to answer
    follow-up questions correctly. We inject this into the system prompt.
    """
    if not history:
        return ""

    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)