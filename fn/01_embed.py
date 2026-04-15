"""fn/01_embed.py — Sentence embeddings on a T4.

The function body runs on a GPU when called via `.remote()`.
Locally (plain call) it runs in-process — useful for unit tests.

Deploy:
    zy deploy fn/01_embed.py

Run locally (no GPU, no network):
    python fn/01_embed.py --local

Run remotely:
    python fn/01_embed.py
"""

import sys

import zylora


@zylora.fn(
    gpu="t4",
    packages=["sentence-transformers"],
)
def embed(text: str) -> list[float]:
    """Embed a sentence using BGE-small (fast, 384-dim)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return model.encode(text).tolist()


if __name__ == "__main__":
    if "--local" in sys.argv:
        # Runs the function body in-process (no GPU required)
        result = embed("Hello from local Python!")
    else:
        # Executes on a T4 GPU via the platform
        result = embed.remote("Hello from a GPU!")

    print(f"Embedding dims : {len(result)}")
    print(f"First 4 values : {result[:4]}")
