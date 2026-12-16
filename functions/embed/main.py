_model = None


def handler(text: str) -> list[float]:
    """Return an embedding. The model is loaded once per GPU and reused."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    return _model.encode(text).tolist()
