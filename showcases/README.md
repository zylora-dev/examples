# Showcase APIs

The three functions Zylora publishes through [Zylora Publish](https://docs.zylora.dev/docs/guides/publish).
Each folder has the function (`main.py`), its libraries (`requirements.txt`), how to run it
(`zylora.toml`) and the listing (`listing.json`).

| Folder | What it does | Models and licences |
|---|---|---|
| [transcribe](./transcribe) | Speech to text with speaker labels | Whisper large-v3-turbo (MIT), ECAPA voices (Apache-2.0) |
| [pdf-markdown](./pdf-markdown) | PDF and scans to Markdown | Docling (MIT), its models (Apache-2.0, CDLA-Permissive-2.0), RapidOCR (Apache-2.0) |
| [remove-background](./remove-background) | Transparent PNG from a photograph | BiRefNet (MIT) |

```bash
cd transcribe
zy deploy
zy publish submit listing.json
```

Publishing is opening in stages; until your account is invited, `zy publish` answers "not found".
