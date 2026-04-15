"""fn/05_background.py — Fire-and-forget with .remote_async() and asyncio.

Shows:
- .remote_async() — dispatch without waiting, returns AsyncJob
- job.result()    — block sync until done
- async path     — aremote() fan-out with asyncio.gather

Deploy:
    zy deploy fn/05_background.py

Run (sync):
    python fn/05_background.py

Run (async fan-out):
    python fn/05_background.py --async
"""

import asyncio
import sys

import zylora


@zylora.fn(
    gpu="a100_80gb",
    packages=["torch", "diffusers", "accelerate"],
    timeout=300,
    concurrency=1,
)
def generate_image(prompt: str, steps: int = 30) -> str:
    """Generate an image with SDXL and return a base64-encoded PNG."""
    import base64
    import io

    import torch
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
    ).to("cuda")

    image = pipe(prompt, num_inference_steps=steps).images[0]
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ── Sync path ──────────────────────────────────────────────────────────────

def run_sync() -> None:
    print("Dispatching image generation job…")
    job = generate_image.remote_async("a neon wolf howling at a cyberpunk moon")
    print(f"Job ID: {job.job_id}  (doing other work…)\n")

    # Block here only when we actually need the result
    b64 = job.result(timeout=300.0, poll_interval=3.0)
    print(f"Done! Image size (base64 chars): {len(b64)}")


# ── Async fan-out path ─────────────────────────────────────────────────────

PROMPTS = [
    "a serene Japanese garden at sunrise, photorealistic",
    "a futuristic lab full of glowing servers, cinematic lighting",
    "a cozy cabin in the snow at night, digital painting",
]


async def run_async() -> None:
    print(f"Generating {len(PROMPTS)} images concurrently…\n")

    results = await asyncio.gather(
        *[generate_image.aremote(p, steps=20) for p in PROMPTS]
    )

    for prompt, b64 in zip(PROMPTS, results):
        print(f"  ✓  {len(b64)} chars  —  {prompt[:55]}")


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--async" in sys.argv:
        asyncio.run(run_async())
    else:
        run_sync()
