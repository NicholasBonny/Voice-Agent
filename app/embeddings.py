from sentence_transformers import SentenceTransformer
from app.config import settings

# Loads model once at import time — runs on CPU, ~80MB
_model = SentenceTransformer(settings.embedding_model)


def embed_text(text: str) -> list[float]:
    """Embed a single text string into a vector."""
    return _model.encode(text).tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in one pass (more efficient)."""
    return _model.encode(texts).tolist()
