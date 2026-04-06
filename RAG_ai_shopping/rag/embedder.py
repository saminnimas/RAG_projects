from sentence_transformers import SentenceTransformer

# Load once (important for performance)
_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text: str):
    return _model.encode(text)
