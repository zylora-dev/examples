"""fn/02_image_caption.py — Image captioning on an A100.

Shows:
- GPU selection (a100_40gb)
- Passing binary data via URL string
- concurrency=1 to prevent model weight duplication per container

Deploy:
    zy deploy fn/02_image_caption.py

Run:
    python fn/02_image_caption.py
"""

import zylora


@zylora.fn(
    gpu="a100_40gb",
    packages=["transformers", "torch", "pillow", "requests"],
    concurrency=1,          # one request per container — model stays in VRAM
    timeout=120,
)
def caption_image(image_url: str) -> str:
    """Return a natural-language caption for the image at `image_url`."""
    import requests
    from PIL import Image
    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    image = Image.open(requests.get(image_url, stream=True, timeout=10).raw).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=50)
    return processor.decode(out[0], skip_special_tokens=True)


if __name__ == "__main__":
    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
    caption = caption_image.remote(url)
    print("Caption:", caption)
