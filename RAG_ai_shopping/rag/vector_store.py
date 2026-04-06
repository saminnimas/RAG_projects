"""Simple wrapper for Qdrant vector search used by the assistant."""
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
from rag.embedder import embed_text

load_dotenv()


QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)
COLLECTION_NAME = 'products'

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


from qdrant_client.http.models import SearchParams

# def search_by_embedding(embedding, top_k=5):
#     results = client.query_points(
#         collection_name=COLLECTION_NAME,
#         query=embedding,
#         limit=top_k,
#         search_params=SearchParams(hnsw_ef=128)
#     )
#     return [point.payload for point in results.points]


def search_by_embedding(embedding, top_k=5):
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[],
        query=embedding,
        limit=top_k
    )

    # Normalize result format
    return [
        {
            "id": point.payload["id"],
            "name": point.payload["name"],
            "price": point.payload["price"],
            "stock": point.payload["stock"]
        }
        for point in result.points
    ]



def search_by_text(text: str, top_k: int = 5):
    emb = embed_text(text)
    return search_by_embedding(emb.tolist(), top_k)
