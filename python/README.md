# Python Examples

Runnable examples for the [`zylora`](https://pypi.org/project/zylora/) Python SDK.

## Setup

```bash
pip install zylora
export ZYLORA_API_KEY=zy_live_...
```

## Examples

| File | What it shows |
|------|--------------|
| [01_hello_gpu.py](./01_hello_gpu.py) | Sync `invoke()` — the simplest possible call |
| [02_async_invoke.py](./02_async_invoke.py) | Async `ainvoke()` with `asyncio` |
| [03_streaming.py](./03_streaming.py) | Live token streaming via SSE |
| [04_batch.py](./04_batch.py) | Parallel `batch()` over a list of inputs |
| [05_background_job.py](./05_background_job.py) | Fire-and-forget job + polling for long workloads |

Run any example directly:

```bash
python python/01_hello_gpu.py
```

All examples read `ZYLORA_API_KEY` from the environment and target your own deployed functions.
Replace `"my-embed-fn"` / `"my-llm-fn"` etc. with the slug of a function you have deployed.
