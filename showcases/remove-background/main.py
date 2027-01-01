"""Background removal with BiRefNet (MIT). Returns a PNG with transparency."""

import base64
import io
import urllib.request

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
# The model ships its own code, so the exact version that was looked at is pinned.
REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"

MODEL = AutoModelForImageSegmentation.from_pretrained(
    "ZhengPeng7/BiRefNet", revision=REVISION, trust_remote_code=True
)
MODEL = MODEL.to("cuda").eval().half()
PREPARE = transforms.Compose(
    [
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def handler(url: str) -> dict:
    if not url.startswith(("https://", "http://")):
        raise ValueError("url must start with http:// or https://")
    request = urllib.request.Request(url, headers={"User-Agent": "zylora-cutout"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("the image is larger than 20 MB")
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("the image has more than 16 million pixels")
    with torch.no_grad():
        mask = MODEL(PREPARE(image).unsqueeze(0).to("cuda").half())[-1].sigmoid().cpu()[0].squeeze()
    cut = image.copy()
    cut.putalpha(transforms.ToPILImage()(mask.float()).resize(image.size))
    out = io.BytesIO()
    cut.save(out, format="PNG")
    return {
        "image_base64": base64.b64encode(out.getvalue()).decode(),
        "width": image.width,
        "height": image.height,
        "images": 1,
    }
