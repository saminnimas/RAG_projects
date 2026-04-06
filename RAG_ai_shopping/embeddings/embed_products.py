"""Generate embeddings for product descriptions and upload to Qdrant.

This script uses `sentence-transformers` by default. You may swap in an API-based
embedding generator (OpenAI/Gemini) by replacing the `embed_texts` function.
"""
import json
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams

load_dotenv()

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
    for idx, (p, v) in enumerate(zip(products, vectors)):
        points.append({
            'id': idx,                
            'vector': v.tolist(),
            'payload': p               # keep original "p1" inside payload
        })

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Uploaded {len(points)} products to Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == '__main__':
    main()