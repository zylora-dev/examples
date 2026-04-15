"""fn/06_always_warm.py — Keep instances alive with min_instances.

By default Zylora scales to zero (min_instances=0).
Set min_instances=1 (or more) to keep a warm container ready at all times
— eliminates cold starts at the cost of a standing reservation fee.

Good for: latency-sensitive APIs, real-time demos, production inference.

Deploy:
    zy deploy fn/06_always_warm.py

Run:
    python fn/06_always_warm.py
"""

import time

import zylora


@zylora.fn(
    gpu="l4",
    packages=["sentence-transformers"],
    min_instances=1,        # always one warm container
    max_instances=8,        # burst up to 8 under load
    concurrency=4,          # 4 concurrent requests per container
)
def embed_fast(text: str) -> list[float]:
    """Sub-100 ms embedding — no cold start because min_instances=1."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return model.encode(text).tolist()


if __name__ == "__main__":
    texts = [
        "First request — should be near-instant (warm container).",
        "Second request — same warm container.",
        "Third request — still warm.",
    ]

    for text in texts:
        t0 = time.perf_counter()
        result = embed_fast.remote(text)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  {elapsed:6.0f} ms  [{len(result)}d]  {text[:50]}")
