# Phase 1 — LEARNINGS.md
> Personal observations from building bare-bones RAG. Every entry is something I saw with my own eyes, not something I read in a tutorial.

---

## Observation 1 — Similarity Scores Are About Meaning, Not Exact Words

**What I saw:**
Queries that matched product names closely returned scores like `0.756` and `0.656`. Products with completely different names returned scores around `0.345`. But sometimes a product that somewhat matched the query only scored `0.4`, which felt unexpectedly low.

**What this actually means:**
The embedding model does not match words — it matches *meaning*. When you ask "cheap wheat flour" and it returns Aashirvaad Atta with a score of `0.75`, that score is not because the words "cheap wheat flour" appeared in the product name. It is because the *meaning* of "cheap wheat flour" lives close to the *meaning* of "whole wheat atta" in 384-dimensional vector space.

The `0.4` case is the more important lesson. A product name that *looks* relevant to you can score low because the embedding text you built for it did not use semantically similar language. The model never sees the product name in isolation — it sees the full `build_embedding_text()` string you constructed. If that string did not contain words close in meaning to the query, the score will be low regardless of the name.

**The rule to remember:**
> Retrieval quality is determined by your embedding text design, not by the product name. The model only knows what you put in `build_embedding_text()`.

**What this means for Phase 2:**
You will improve `build_embedding_text()` to include Hindi synonyms, category keywords, and price signals so that semantically related queries find the right products more reliably.

---

## Observation 2 — The System Prompt Stopped Out-of-Scope Answers, But Retrieval Still Ran

**What I saw:**
When I asked an off-topic question, the chatbot responded correctly — it did not answer. The system prompt instruction "do not answer anything unrelated to grocery" worked.

**What I need to understand more deeply:**
The system prompt stopped the *answer*, but it did not stop the *pipeline*. Here is what actually happened behind the scenes:

```
User asks: "What is the weather in Mumbai?"
         ↓
Qdrant still ran — it embedded the query and searched for similar products
         ↓
Groq still ran — it received the products and the query
         ↓
Groq followed the instruction and refused to answer
         ↓
You got a safe response — but you paid for TWO API calls and one vector search
```

The system prompt is a generation-level guardrail. It is applied *after* retrieval and *after* the LLM is called. It costs money and time on every single out-of-scope question.

**What this means for Phase 2:**
The guard chain runs *before* retrieval and *before* the generation LLM call. It uses a cheap, fast LLM call to detect scope and returns immediately if the question is out of scope — saving the vector search and the full generation call entirely. This is why the guard exists as a separate step and not just a line in the system prompt.

---

## Observation 3 — Follow-up Questions Appeared to Work, But for the Wrong Reason

**What I saw:**
When I asked "the cheaper one" as a follow-up, the bot gave back product prices. It seemed like it understood the follow-up.

**What actually happened:**
This only worked because "the cheaper one" was semantically similar enough to product descriptions that Qdrant retrieved some atta products anyway. The chatbot did not *remember* the previous question. It made a new, independent retrieval call and happened to find relevant products.

Test this to prove it: Start a fresh conversation. Ask only "the cheaper one" as your very first message with no prior context. The bot will still return some products — not because it understood a follow-up, but because "cheaper" is semantically close to words like "price" and "affordable" in the product embeddings.

Now test this: Ask "show me atta options". Then ask "tell me about the second one." The bot will not know what "the second one" refers to because there is no memory of the first response. Each request is completely independent.

**The rule to remember:**
> Every request in Phase 1 is stateless. The chatbot has no memory of what it said before. Any follow-up that appears to work is a coincidence of semantic similarity, not actual conversation tracking.

**What this means for Phase 2:**
`RedisChatMessageHistory` stores the last 3 conversation turns. The follow-up query is sent to the LLM alongside the history, so "the cheaper one" is understood in the context of the previous message. Without this, every query is question number one.

---

## Observation 4 — The Same Query Hit Groq Twice and That Is a Real Cost Problem

**What I saw:**
Sending the exact same query twice resulted in two separate Groq API calls. Both calls returned nearly identical answers.

**What this actually means:**
At small scale this seems harmless. At production scale it compounds quickly.

Consider a grocery app with 10,000 daily active users. The query "show me atta options" gets asked approximately 500 times per day — it is one of the most common queries on any grocery platform. Without caching, that is 500 Groq calls per day for a question whose answer barely changes between requests. The product catalog does not update every minute.

The cost is not just money. Each Groq call adds 300–800ms of latency. A cached response returns in under 5ms. The user experience difference is significant.

**The rule to remember:**
> Product queries are not personalized. "Show me atta options" has the same answer for every user. There is no reason to call the LLM more than once per unique query within a reasonable time window.

**What this means for Phase 2:**
Before any LLM or retrieval call, compute `sha256(normalized_query)` and check Redis. If the answer is cached, return it immediately. Write to the cache with a 1800-second TTL after every new generation. This single change reduces LLM costs by 60–80% on a real grocery catalog where the same queries repeat constantly.

---

## Observation 5 — The LLM Respected the System Prompt and Did Not Hallucinate

**What I saw:**
When I asked about a product not in my catalog, the chatbot correctly said it was not available rather than inventing one.

**Why this happened:**
The system prompt contains: *"Answer ONLY using the product information provided below. Do NOT invent products, prices, or details that are not in the context."* This instruction worked correctly.

**What I need to understand more deeply:**
This worked because the instruction was explicit and the model is well-trained to follow it. But this is not guaranteed. LLMs are probabilistic — they do not follow rules the way code does. There are three situations where hallucination can still sneak through even with this instruction:

First, if the context contains a product that is *somewhat* related to what the user asked about, the LLM might extrapolate details that are not in the payload — for example, inventing a nutritional claim that was not in your product description.

Second, if your system prompt is too long or complex, the model's attention on specific instructions weakens. The "do not hallucinate" instruction buried at the end of a 2000-token system prompt is less effective than the same instruction at the beginning.

Third, at higher temperatures (0.7+) the model is more creative and more likely to invent. Phase 1 uses `temperature=0.3` which keeps it factual. Never raise temperature on a RAG system without testing hallucination rates.

**The rule to remember:**
> The system prompt is your first defense against hallucination. Retrieval quality is your second. If you retrieve the right products with complete payloads, the LLM has no reason to invent anything.

**What this means for Phase 2 and beyond:**
Hallucination prevention is a layered strategy: explicit system prompt instructions + low temperature + complete payload data + score thresholds that reject low-confidence retrievals. Phase 1 only has the first two layers.

---

## Observation 6 — Price Filtering Was Completely Ignored by Retrieval

**What I saw:**
Asking "show me atta under ₹200" returned products priced at ₹294.5 and ₹270. The retrieval system ignored the price constraint entirely and returned semantically similar products regardless of their price.

**Why this happened — the core misunderstanding to fix:**
Semantic retrieval matches *meaning*, not *structure*. The query "atta under ₹200" is semantically close to all atta products because the word "atta" dominates the meaning. The number "200" and the word "under" are not structural filters — they are just tokens in a sentence that the embedding model processes like any other words.

The embedding model does not understand "under ₹200" as a constraint. It understands it as *part of the meaning* of the query. And since all atta products contain the word "atta" in their embedding text, they all score similarly regardless of their price.

**The exact failure chain:**
```
Query: "show me atta under ₹200"
         ↓
Embedded as a 384-dim vector — price constraint is lost here
         ↓
Qdrant finds most similar vectors — all atta products score high
         ↓
No price filter was passed to Qdrant — it has no idea ₹200 was mentioned
         ↓
Groq receives expensive atta products in context
         ↓
Groq follows the context and describes those products
         ↓
User sees products above ₹200
```

The LLM did not fail here. Retrieval failed. The LLM can only work with what retrieval gives it. This is the most important debugging lesson in all of RAG.

**The rule to remember:**
> Semantic search answers "what is this about?" — it cannot answer "is this price below 200?" Structured constraints require structured filters, not semantic matching.

**What this means for Phase 2:**
The intent chain extracts `{"price_max": 200, "category": "Flour"}` from the query text. These are passed as hard filters to Qdrant's `search()` call, which applies them at the database level before returning results. The semantic search then runs only on the filtered subset. The price constraint is enforced by the database, not by the LLM.

---

## The Pattern Across All Six Observations

Every failure maps to a specific Phase 2 component:

| What Failed | Root Cause | Phase 2 Fix |
|---|---|---|
| Obs 1 — Low score for relevant product | Weak embedding text | Better `build_embedding_text()` with synonyms |
| Obs 2 — Full pipeline ran for off-scope query | No early exit | Guard chain before retrieval |
| Obs 3 — No real follow-up memory | Stateless requests | `RedisChatMessageHistory` |
| Obs 4 — Same query hit LLM twice | No caching | Redis response cache with TTL |
| Obs 5 — Hallucination risk is always present | LLM is probabilistic | Score thresholds + complete payloads |
| Obs 6 — Price filter ignored | Semantic search has no structure | Metadata filters passed to Qdrant |

**The single most important thing Phase 1 taught me:**

The LLM is the last step in the pipeline and the least likely source of failure. When an answer is wrong, check retrieval first. Use `/search` to see exactly what Qdrant returned before the LLM ever saw it. If retrieval is wrong, no prompt engineering will save the answer.

---

*Phase 1 complete. Every failure above is a component I will build in Phase 2.*