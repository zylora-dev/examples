"""Four times image upscaling with Real-ESRGAN (BSD-3-Clause)."""

import base64
import io
import urllib.request

import numpy
import torch
from PIL import Image, ImageOps
from spandrel import ModelLoader

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 1280 * 1280
TILE, OVERLAP, SCALE = 512, 16, 4
WEIGHTS = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"

PATH = "/tmp/RealESRGAN_x4plus.pth"
torch.hub.download_url_to_file(WEIGHTS, PATH, hash_prefix=SHA256, progress=False)
MODEL = ModelLoader().load_from_file(PATH).model.to("cuda").eval().half()
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def _enlarge(image: Image.Image) -> Image.Image:
    source = torch.from_numpy(numpy.array(image)).permute(2, 0, 1)[None].half().cuda() / 255
    _, _, height, width = source.shape
    result = torch.zeros((3, height * SCALE, width * SCALE), dtype=torch.uint8)
    # Tiles keep memory flat; each is cut with a margin that is thrown away, to hide seams.
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            y0, x0 = max(top - OVERLAP, 0), max(left - OVERLAP, 0)
            y1, x1 = min(top + TILE + OVERLAP, height), min(left + TILE + OVERLAP, width)
            with torch.no_grad():
                out = MODEL(source[:, :, y0:y1, x0:x1])[0].clamp(0, 1).mul(255).byte().cpu()
            h, w = min(TILE, height - top), min(TILE, width - left)
            cut_y, cut_x = (top - y0) * SCALE, (left - x0) * SCALE
            result[:, top * SCALE : (top + h) * SCALE, left * SCALE : (left + w) * SCALE] = out[
                :, cut_y : cut_y + h * SCALE, cut_x : cut_x + w * SCALE
            ]
    return Image.fromarray(result.permute(1, 2, 0).numpy())


def handler(url: str) -> dict:
    if not url.startswith(("https://", "http://")):
        raise ValueError("url must start with http:// or https://")
    request = urllib.request.Request(url, headers={"User-Agent": "zylora-upscale"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("the image is larger than 10 MB")
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("the image has more than 1.6 million pixels")
    large = _enlarge(image)
    out = io.BytesIO()
    large.save(out, format="JPEG", quality=92)
    return {
        "image_base64": base64.b64encode(out.getvalue()).decode(),
        "width": large.width,
        "height": large.height,
        "images": 1,
    }
