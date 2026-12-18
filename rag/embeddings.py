# rag/embeddings.py
from functools import lru_cache
from api.config import get_settings


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def embed_text(text: str) -> list[float]:
    vec = _model().encode(text, normalize_embeddings=True)
    out = [float(x) for x in vec]
    expected = get_settings().embedding_dim
    if len(out) != expected:
        raise ValueError(f"embedding dim {len(out)} != configured {expected}; check embedding_model")
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    vecs = _model().encode(texts, normalize_embeddings=True)
    return [[float(x) for x in row] for row in vecs]
