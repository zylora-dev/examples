"""fn/04_batch_map.py — Parallel batch inference with .map().

.map() dispatches every input as a separate remote invocation and
collects results in order. Much faster than calling .remote() in a loop.

Deploy:
    zy deploy fn/04_batch_map.py

Run:
    python fn/04_batch_map.py
"""

zylora_fn = None  # forward ref, defined below

import zylora


@zylora.fn(
    gpu="t4",
    packages=["sentence-transformers"],
)
def embed(text: str) -> list[float]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return model.encode(text).tolist()


SENTENCES = [
    "Zylora makes GPU inference stupidly easy.",
    "Scale to zero means you pay nothing when idle.",
    "The decorator API feels like writing normal Python.",
    "Batch inference slashes latency for bulk workloads.",
    "Cold starts are under 10 seconds on T4.",
]

if __name__ == "__main__":
    print(f"Embedding {len(SENTENCES)} sentences in parallel…\n")

    batch = embed.map(SENTENCES)

    print(f"Total cost : {batch.total_cost_cents}¢")
    print(f"Succeeded  : {batch.succeeded} / {batch.total}\n")

    for item, sentence in zip(batch.results, SENTENCES):
        status = "✓" if item.status == "completed" else "✗"
        dims = len(item.output) if item.output else 0
        print(f"  {status}  [{dims}d]  {sentence}")
