# `@zylora.fn` Decorator Examples

The `@zylora.fn()` decorator is the heart of Zylora.  
Write a normal Python function → run it locally during development → call `.remote()` to execute it on a real GPU in the cloud.

```
fn/
  01_embed.py           Sentence embeddings on a T4
  02_image_caption.py   Image → text on an A100 (cold-start warm-up trick)
  03_llm_stream.py      Token streaming from an LLM on an H100
  04_batch_map.py       Parallel map across inputs with .map()
  05_background.py      Fire-and-forget with .remote_async() + .aremote()
  06_always_warm.py     Keep instances alive (min_instances > 0)
  07_latency_routing.py Latency-optimised GPU routing
```

## How it works

```
           local call         → fn runs in-process (fast iteration)
fn.remote(…)                  → deployed version on GPU
fn.map([…])                   → parallel batch on GPU
fn.stream(…)                  → SSE token stream from GPU
fn.remote_async(…)            → fire-and-forget, returns job handle
```

## Setup

```bash
pip install zylora
export ZYLORA_API_KEY=zyl_...
```

The decorated function **must be deployed** (via `zy deploy`) before
`.remote()` / `.map()` / `.stream()` will work.
