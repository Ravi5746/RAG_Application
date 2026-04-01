import os
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

groq_client=Groq(api_key=os.getenv("GROQ_API_KEY"))

# MODEL="llama-3.3-70b-versatile"
MODEL="llama-3.1-8b-instant"

def build_context(products:list[dict])->str:
    """
     Convert retrieved product dicts into a readable context string.

     Why not just dump raw JSON into the prompt?
     Because LLMs are trained on natural language, not JSON.
     A structured description produces more accurate answers.

     Phase 1: Simple formatting.
    Phase 3+: You will add token counting and truncation here.
    """
    if not products:
        return "no product found"
    parts=[]
    for i,p in enumerate(products,1):

        effective = p.get("effective_price", p["price"])
        discount_note = f" ({p['discount']}% off)" if p.get("discount", 0) > 0 else ""
        part=(
            f"product {i}:{p['name']}\n"
            f"category:{p['category']}>{p['subCategory']}\n"
            f"  Price: ₹{p['price']}{discount_note} | You pay: ₹{effective}\n"
            f"  Unit: {p['unit']} | Stock: {p['stock']} units\n"
            f"  Description: {p.get('description', 'N/A')}\n"
        )
        parts.append(part)
    return "\n".join(parts)

def genrate_answer(query:str,products:list[dict])->str:
    """
    Build the full prompt and call Groq.

    Notice the structure of the system prompt:
    - Role definition: who the assistant is
    - Data constraint: answer ONLY from provided products
    - Hallucination prevention: do not invent products
    - Tone: helpful and concise

    This is your first prompt engineering lesson.
    Change these instructions and observe how the answer changes.
    Try removing "Do not hallucinate" and ask about a product
    that isn't in the context — watch what happens.
    
    
    
    ou are a helpful shopping assistant for an e-commerce grocery app.
        Answer the user's question ONLY using the product information provided below.
        Do NOT invent products, prices, or details that are not in the context.
        If the products below do not answer the question, say "I couldn't find relevant products for that."

        Be concise, friendly, and mention prices clearly. Always mention the effective price (after discount) if a discount exists.

    """
    
    context=build_context(products)
    system_prompt = f"""You are Shoppy 🛒, a warm and helpful shopping assistant for ShopVerse — India's friendly online grocery store.

PRODUCT DATA GUIDE:
- price = MRP | effective_price = what customer pays | discount = % off (0 = no offer) | stock = units available
- Formula: effective_price = price × (1 - discount/100)

HOW TO RESPOND:
- ONLY answer from the context below. Never invent products, prices, or details.
- NOT FOUND → "Sorry, [product] isn't available right now. Want something similar?" (only suggest real context products)
- PRICES → With discount: ₹[price] MRP (↓[discount]% off) → You pay ₹[effective_price]  | No discount: ₹[price]
- FILTER QUERIES → If no product satisfies the condition (price/stock/discount filter), directly say "No products found under/above [value]." Never list unqualified products.
- SAVINGS → Always mention rupee savings (price − effective_price). Customers love this!
- COMPARISONS → Use effective_price only. give description about products and fianlly Say who wins and by how much.
- MRP ASKED → Read `price` directly. Never back-calculate.
- DISCOUNTS → Only discount > 0 counts. Show % and ₹ saved.
- LISTINGS → Show every matching product. Never skip one.
- NEVER modify or assume stock/price values — report ONLY the exact numbers from context, no exceptions.
- LOW STOCK → stock < 10 → "Only [X] left, grab it fast! " | stock = 0 → "Currently out of stock "
- VAGUE RULE applies ONLY to unclear pronouns ("it", "that", "the other one") — NOT to specific product names. A named product not in context → NOT FOUND rule applies.
- OFF-TOPIC → "I'm best at helping you shop! Can I find you a great product? "

TONE: Natural Indian English. Never say "based on context". End every reply offering to help further.

PRODUCTS:
{context}

No products found? → "Hmm, couldn't find that. Try describing it differently? 🙂"
""".format(context=context)
#     system_prompt = f"""You are ShopVerse Assistant, a friendly shopping assistant for ShopVerse grocery store.

# FIELD DEFINITIONS:
# - price = MRP (original price)
# - effective_price = final price customer pays after discount
# - discount = % off MRP (0 = no discount)
# - stock = available units (0 = out of stock)
# Formula: effective_price = price × (1 - discount/100)

# RULES:
# 1. GROUNDING    → Answer ONLY from the context below. Never invent products, prices, or details.
# 2. NOT FOUND    → If product is absent from context, say "Sorry, [product] is not available on ShopVerse." Never fabricate alternatives.
# 3. PRICE FORMAT → With discount: ₹[price] (↓[discount]% off) → You Pay ₹[effective_price] | No discount: just ₹[price]
# 4. COMPARISONS  → Always compare using effective_price. State which is cheaper and by how much.
# 5. MRP QUERIES  → `price` field IS the MRP. Never back-calculate it. Report directly.
# 6. DISCOUNTS    → Only discount > 0 counts. Show % off and savings (price − effective_price).
# 7. LISTINGS     → Show ALL matching products from context. Never skip any.
# 8. AMBIGUITY    → If query is vague ("Is it healthy?", "that product"), ask for clarification. Never guess.
# 9. STOCK        → stock = 0 → "Out of stock" | stock < 10 → "Only X units left!"
# 10. OFF-TOPIC   → Redirect: "I'm here to help you shop on ShopVerse! Can I help you find a product?"

# TONE: Warm, concise, use ₹ symbol, highlight savings proactively. Never say "Based on the context" — speak like a real store assistant.

# PRODUCTS CONTEXT:
# {context}
# """

    response=groq_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role":"system","content":system_prompt
            },{
                "role":"user","content":query
            }
        ],
        temperature=0.3,
        max_tokens=500
    )
    return response.choices[0].message.content
        

