# AI Product Assistant - Prototype Scaffold

This canvas contains a ready-to-use project scaffold for the prototype described in your requirements. Files included below are written as code blocks so you can copy them into files or iterate in the canvas.

---

## File: `data/products.json`

```json
[
  {"id": "p1", "name": "Apple iPhone 13", "price": 599, "description": "A15 Bionic chip, 12MP dual camera, 6.1-inch OLED.", "stock": 12},
  {"id": "p2", "name": "Apple iPhone 12", "price": 499, "description": "A14 Bionic, 12MP dual camera, 6.1-inch OLED.", "stock": 8},
  {"id": "p3", "name": "Samsung Galaxy S21", "price": 699, "description": "Exynos/Snapdragon, triple camera system, 8GB RAM.", "stock": 10},
  {"id": "p4", "name": "Samsung Galaxy A54", "price": 349, "description": "Mid-range with 50MP camera, long battery life.", "stock": 20},
  {"id": "p5", "name": "Google Pixel 7a", "price": 499, "description": "Tensor G2, excellent low-light camera, clean Android.", "stock": 15},
  {"id": "p6", "name": "OnePlus Nord N20", "price": 279, "description": "Value midrange, AMOLED display, decent camera for price.", "stock": 18},
  {"id": "p7", "name": "Xiaomi Redmi Note 12", "price": 199, "description": "Great value, large battery, capable camera for budget.", "stock": 25},
  {"id": "p8", "name": "Motorola Moto G Power", "price": 159, "description": "Huge battery life, basic cameras, budget-friendly.", "stock": 30},
  {"id": "p9", "name": "Sony Xperia 10 IV", "price": 449, "description": "Balanced camera quality, compact design.", "stock": 9},
  {"id": "p10", "name": "Nokia G50", "price": 179, "description": "Reliable build, clean Android, affordable.", "stock": 22}
]
```

---

## File: `requirements.txt`

```
fastapi
uvicorn[standard]
qdrant-client
sentence-transformers
numpy
pydantic
requests
python-dotenv
```

Notes: If you plan to use OpenAI/Gemini embeddings, you can add `openai` or other client libraries.

---

## File: `embeddings/embed_products.py`

```python
"""Generate embeddings for product descriptions and upload to Qdrant.

This script uses `sentence-transformers` by default. You may swap in an API-based
embedding generator (OpenAI/Gemini) by replacing the `embed_texts` function.
"""
import json
import os
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'products.json')
QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)

MODEL_NAME = 'all-MiniLM-L6-v2'  # small, fast embedding model
COLLECTION_NAME = 'products'


def load_products(path=DATA_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def embed_texts(texts):
    model = SentenceTransformer(MODEL_NAME)
    return model.encode(texts, show_progress_bar=True, normalize_embeddings=True)


def main():
    products = load_products()
    texts = [p['description'] + ' ' + p['name'] for p in products]
    vectors = embed_texts(texts)

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    # Create collection if not exists
    try:
        client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vectors.shape[1], distance='Cosine')
        )
    except Exception:
        pass

    # Upload points with metadata
    points = []
    for p, v in zip(products, vectors):
        points.append({
            'id': p['id'],
            'vector': v.tolist(),
            'payload': p
        })

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Uploaded {len(points)} products to Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == '__main__':
    main()
```

---

## File: `rag/vector_store.py`

```python
"""Simple wrapper for Qdrant vector search used by the assistant."""
from qdrant_client import QdrantClient
import os

QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)
COLLECTION_NAME = 'products'

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def search_by_embedding(embedding, top_k=5):
    resp = client.search(collection_name=COLLECTION_NAME, query_vector=embedding, limit=top_k)
    # Each hit has .id and .payload
    return [hit.payload for hit in resp]

```

---

## File: `agent/intent.py`

```python
"""Lightweight intent classifier + entity extractor.

This is intentionally simple: it uses keyword matching and some regexes. You may
replace it with an LLM-based classifier if you prefer.
"""
import re
from typing import Dict, Any


def classify_intent(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ['add', 'put', 'cart']):
        return 'add_to_cart'
    if any(k in t for k in ['create order', 'place order', 'checkout', 'create an order', 'order for me']):
        return 'create_order'
    if any(k in t for k in ['price of', 'what is the price', 'how much is']):
        return 'price_query'
    if any(k in t for k in ['best', 'recommend', 'suggest', 'good phone']):
        return 'recommendation'
    if 'under' in t or 'below' in t or 'less than' in t:
        return 'product_search'
    # default to search/recommendation
    return 'product_search'


def extract_entities(text: str) -> Dict[str, Any]:
    entities = {'budget': None, 'product_name': None, 'quantity': 1}

    # budget
    m = re.search(r'(?:under|below|less than)\s*([\d,]+)', text.lower())
    if m:
        entities['budget'] = int(m.group(1).replace(',', ''))

    # price expressed with currency symbol
    m2 = re.search(r'\$\s*([\d,]+)', text)
    if m2:
        entities['budget'] = int(m2.group(1).replace(',', ''))

    # quantity
    m3 = re.search(r'\b(\d+)\s*(?:pieces|qty|quantity|units|x)\b', text.lower())
    if m3:
        entities['quantity'] = int(m3.group(1))

    # product name heuristic: look for known product tokens in text (simple)
    # real code should fuzzy-match against catalog
    # We'll leave product_name empty here; assistant will try to match against results

    return entities
```

---

## File: `api/server.py`

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import os
from agent.intent import classify_intent, extract_entities
from rag.vector_store import search_by_embedding
from sentence_transformers import SentenceTransformer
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


class AssistantRequest(BaseModel):
    message: str


@app.post('/add-to-cart')
async def add_to_cart(payload: dict):
    product_id = payload.get('product_id')
    qty = int(payload.get('quantity', 1))
    product = next((p for p in PRODUCTS if p['id'] == product_id), None)
    if not product:
        raise HTTPException(status_code=404, detail='Product not found')
    if product['stock'] < qty:
        raise HTTPException(status_code=400, detail='Not enough stock')
    CART.append({'product_id': product_id, 'quantity': qty})
    return {'status': 'ok', 'cart': CART}


@app.post('/create-order')
async def create_order():
    if not CART:
        raise HTTPException(status_code=400, detail='Cart is empty')
    order = {'id': f'order_{len(ORDERS)+1}', 'items': CART.copy()}
    ORDERS.append(order)
    CART.clear()
    return {'status': 'ok', 'order': order}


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
        if entities['budget']:
            filtered = [r for r in results if r['price'] <= entities['budget']]
        if not filtered:
            return {'answer': 'No products match your criteria.'}

        # return top 3
        summary = [{ 'id': r['id'], 'name': r['name'], 'price': r['price'], 'stock': r['stock']} for r in filtered[:3]]
        return {'answer': 'Here are some options:', 'products': summary}

    elif intent == 'add_to_cart':
        # try to find product by name in the message
        # naive approach: match known product names
        found = None
        for p in PRODUCTS:
            if p['name'].lower() in text.lower():
                found = p
                break
        if not found:
            # fallback: run vector search to find candidate
            emb = model.encode(text, normalize_embeddings=True)
            res = search_by_embedding(emb.tolist(), top_k=1)
            found = res[0] if res else None
        if not found:
            raise HTTPException(status_code=404, detail='Could not identify product to add to cart')
        # call add-to-cart endpoint
        resp = requests.post('http://localhost:8000/add-to-cart', json={'product_id': found['id'], 'quantity': entities.get('quantity',1)})
        return resp.json()

    elif intent == 'create_order':
        resp = requests.post('http://localhost:8000/create-order')
        return resp.json()

    return {'answer': "Sorry, I couldn't handle that request."}
```

---

## File: `docs/architecture.md`

```markdown
# Architecture

- FastAPI backend exposing action endpoints and assistant endpoint
- Qdrant vector store for product vectors
- Embeddings produced using SentenceTransformers (or alternative API)
- Assistant logic: lightweight intent detection + RAG for product answers

Scaling notes, monitoring, and security ideas are included here in later iterations.
```

---

## How to run (locally)

1. Create a Python virtualenv and install requirements:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Start Qdrant (Docker):

```bash
docker run -p 6333:6333 qdrant/qdrant
```

3. Run the embedding upload script:

```bash
python embeddings/embed_products.py
```

4. Start the API server:

```bash
uvicorn api.server:app --reload --port 8000
```

5. Send requests to `/assistant` or `/add-to-cart`.

---

If you want, I can now:
- run (simulate) tests for example queries and responses
- refine the intent classifier to use fuzzy matching
- swap sentence-transformers for an API-based embedding
- create deploy scripts (docker-compose)

Tell me which next step you want and I will proceed.

