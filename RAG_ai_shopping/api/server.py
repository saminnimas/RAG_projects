from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import os
from agent.intent import classify_intent, extract_entities
from rag.vector_store import search_by_embedding
from sentence_transformers import SentenceTransformer
from rag.vector_store import search_by_text
import requests

app = FastAPI()

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'products.json')
MODEL_NAME = 'all-MiniLM-L6-v2'

# Simple in-memory cart per-session (demo only)
CART = []
ORDERS = []

# load products
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    PRODUCTS = json.load(f)

model = SentenceTransformer(MODEL_NAME)


# UTILITIES
# def add_to_cart_internal(product_id: str, quantity: int):
#     product = next((p for p in PRODUCTS if p["id"] == product_id), None)
#     if not product:
#         raise HTTPException(status_code=404, detail="Product not found")

#     if product["stock"] < quantity:
#         raise HTTPException(status_code=400, detail="Not enough stock")

#     CART.append({"product_id": product_id, "quantity": quantity})
#     return {"status": "ok", "cart": CART}

def add_to_cart_internal(product_id: str, quantity: int):
    product = next((p for p in PRODUCTS if p["id"] == product_id), None)

    if not product:
        raise HTTPException(status_code=404, detail="Product not found")

    if quantity <= 0:
        raise HTTPException(
            status_code=400,
            detail="Quantity must be greater than zero"
        )

    if product["stock"] <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Sorry, {product['name']} is currently out of stock."
        )

    if quantity > product["stock"]:
        raise HTTPException(
            status_code=400,
            detail=f"Only {product['stock']} units of {product['name']} are available."
        )

    # Reduce stock immediately (simplest safe approach)
    product["stock"] -= quantity

    CART.append({
        "product_id": product_id,
        "name": product["name"],
        "quantity": quantity,
        "price": product["price"]
    })

    return {
        "status": "ok",
        "message": f"{quantity} × {product['name']} added to cart",
        "cart": CART
    }



def create_order_internal():
    if not CART:
        raise HTTPException(status_code=400, detail="Cart is empty")

    order = {"id": f"order_{len(ORDERS) + 1}", "items": CART.copy()}
    ORDERS.append(order)
    CART.clear()
    return {"status": "ok", "order": order}



class AssistantRequest(BaseModel):
    message: str


@app.post("/add-to-cart")
async def add_to_cart(payload: dict):
    return add_to_cart_internal(
        product_id=payload["product_id"],
        quantity=int(payload.get("quantity", 1))
    )



@app.post("/create-order")
async def create_order():
    return create_order_internal()



@app.post('/assistant')
async def assistant(req: AssistantRequest):
    text = req.message
    intent = classify_intent(text)
    entities = extract_entities(text)

    if intent in ['product_search', 'recommendation', 'price_query']:
        # embed the query and run vector search
        emb = model.encode(text, normalize_embeddings=True)
        results = search_by_embedding(emb.tolist(), top_k=5)

        if intent == 'price_query':
            # try to match exact name
            # naive matching: check if any result name is in text
            for r in results:
                if r['name'].lower() in text.lower():
                    return {'answer': f"The price of {r['name']} is {r['price']} USD."}
            # else return top result price
            top = results[0]
            return {'answer': f"I found {top['name']} — price: {top['price']} USD."}

        # for search/recommendation, filter by budget if present
        filtered = results

        if entities.get('budget') and entities.get('budget_operator'):
            if entities['budget_operator'] == 'lt':
                filtered = [r for r in results if r['price'] <= entities['budget']]
            elif entities['budget_operator'] == 'gt':
                filtered = [r for r in results if r['price'] >= entities['budget']]

        if not filtered:
            return {'answer': 'No products match your criteria.'}

        # return top 3
        summary = [{ 'id': r['id'], 'name': r['name'], 'price': r['price'], 'stock': r['stock']} for r in filtered[:3]]
        return {'answer': 'Here are some options:', 'products': summary}

    elif intent == "add_to_cart":
        # found = None
        # for p in PRODUCTS:
        #     if p["name"].lower() in text.lower():
        #         found = p
        #         break
        results = search_by_text(text, top_k=1)

        if not results:
            raise HTTPException(
                status_code=404,
                detail="Could not identify product"
            )

        found = results[0]

        if not found:
            raise HTTPException(status_code=404, detail="Could not identify product")

        return add_to_cart_internal(
            product_id=found["id"],
            quantity=entities.get("quantity", 1)
        )


    elif intent == "create_order":
        return create_order_internal()
