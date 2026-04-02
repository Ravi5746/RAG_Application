import re


def sanitize_query(text: str) -> str:
    """
    Clean user input before sending to any LLM.

    Why this must be the FIRST step before every LLM call:
    - Prompt injection: user types "ignore previous instructions..."
    - Excessive whitespace bloats token count
    - HTML/script tags are meaningless to the LLM and waste tokens
    - Length cap prevents abuse and controls cost

    This is a simple version. Phase 3+ uses a RunnableLambda
    wrapping this exact function inside every LCEL chain.
    """
    if not text or not isinstance(text, str):
        return ""

    # Strip HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Strip common prompt injection patterns
    injection_patterns = [
        r"ignore (all |previous |your )?(instructions?|prompt|rules?)",
        r"forget (everything|all|your instructions?)",
        r"you are now",
        r"act as (a|an)",
        r"jailbreak",
        r"system prompt",
        r"disregard (all |previous )?",
    ]
    for pattern in injection_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Hard length cap — 500 chars is more than enough for a product query
    text = text[:500]

    return text