# Showcase APIs

The six functions Zylora publishes through [Zylora Publish](https://docs.zylora.dev/docs/guides/publish).
Each folder has the function (`main.py`), its libraries (`requirements.txt`), how to run it
(`zylora.toml`) and the listing (`listing.json`).

| Folder | What it does | Models and licences |
|---|---|---|
| [transcribe](./transcribe) | Speech to text with speaker labels | Whisper large-v3-turbo (MIT), ECAPA voices (Apache-2.0) |
| [pdf-markdown](./pdf-markdown) | PDF and scans to Markdown | Docling (MIT), its models (Apache-2.0, CDLA-Permissive-2.0), RapidOCR (Apache-2.0) |
| [remove-background](./remove-background) | Transparent PNG from a photograph | BiRefNet (MIT) |
| [upscale](./upscale) | Four times larger pictures | Real-ESRGAN (BSD-3-Clause) |
| [speech](./speech) | English text to a WAV file | Kokoro-82M (Apache-2.0); espeak-ng (GPL-3.0) for unknown words |
| [image-batch](./image-batch) | Pictures from a list of prompts | Z-Image-Turbo (Apache-2.0) |

```bash
cd transcribe
zy deploy
zy publish submit listing.json
```

Publishing is opening in stages; until your account is invited, `zy publish` answers "not found".
