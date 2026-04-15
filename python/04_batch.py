"""04_batch.py — Parallel batch invocation with batch().

batch() sends every item in the list as a separate invocation and runs
them in parallel on the platform, returning results in input order.

Run:
    python 04_batch.py
"""

from zylora import Zylora

zy = Zylora()

sentences = [
    "The quick brown fox jumps over the lazy dog.",
    "Zylora makes serverless GPU inference easy.",
    "Embeddings power semantic search and RAG pipelines.",
    "Scale to zero when idle; pay only per GPU-second.",
]

batch = zy.batch("my-embed-fn", [{"text": s} for s in sentences])

print(f"Got {len(batch.results)} embeddings  (total cost: {batch.total_cost_cents}¢)\n")

for item, sentence in zip(batch.results, sentences):
    if item.status == "completed":
        dims = len(item.output)
        print(f"  ✓  [{dims}d]  {sentence[:50]}")
    else:
        print(f"  ✗  {item.error}  —  {sentence[:50]}")
