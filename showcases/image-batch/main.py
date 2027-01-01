"""Images from a list of prompts with Z-Image-Turbo (Apache-2.0)."""

import base64
import io

import torch
from diffusers import ZImagePipeline

MAX_PROMPTS = 8
MAX_PROMPT_CHARS = 1000
SIZES = (512, 768, 1024)
REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"

PIPE = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo", revision=REVISION, torch_dtype=torch.bfloat16
).to("cuda")


def handler(prompts: list, width: int = 1024, height: int = 1024, seed: int = 0) -> dict:
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_PROMPTS:
        raise ValueError(f"prompts must be a list of 1 to {MAX_PROMPTS} texts")
    if not all(isinstance(p, str) and 0 < len(p) <= MAX_PROMPT_CHARS for p in prompts):
        raise ValueError(f"each prompt must be 1 to {MAX_PROMPT_CHARS} characters")
    if width not in SIZES or height not in SIZES:
        raise ValueError(f"width and height must each be one of {SIZES}")
    images = []
    for index, prompt in enumerate(prompts):
        image = PIPE(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=9,
            guidance_scale=0.0,
            generator=torch.Generator("cuda").manual_seed(seed + index),
        ).images[0]
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=92)
        images.append(base64.b64encode(out.getvalue()).decode())
    return {"images_base64": images, "count": len(images)}
