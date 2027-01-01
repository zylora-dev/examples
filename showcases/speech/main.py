"""Text to speech with Kokoro-82M (Apache-2.0). Returns a WAV file."""

import base64
import io

import numpy
import soundfile
from kokoro import KModel, KPipeline

MAX_CHARS = 5000
RATE = 24000
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
# American and British English voices.
VOICES = ("af_heart", "af_bella", "am_michael", "bf_emma", "bm_george")

MODEL = KModel(repo_id="hexgrad/Kokoro-82M").to("cuda").eval()
PIPELINES = {
    code: KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", model=MODEL) for code in "ab"
}
for voice in VOICES:
    PIPELINES[voice[0]].load_voice(voice)


def handler(text: str, voice: str = "af_heart", speed: float = 1.0) -> dict:
    text = text.strip()
    if not text:
        raise ValueError("text is empty")
    if len(text) > MAX_CHARS:
        raise ValueError(f"text is longer than {MAX_CHARS} characters")
    if voice not in VOICES:
        raise ValueError(f"voice must be one of {', '.join(VOICES)}")
    if not 0.5 <= speed <= 2.0:
        raise ValueError("speed must be between 0.5 and 2.0")
    parts = [audio.cpu().numpy() for _, _, audio in PIPELINES[voice[0]](text, voice=voice, speed=speed)]
    if not parts:
        raise ValueError("there was nothing to speak")
    audio = numpy.concatenate(parts)
    out = io.BytesIO()
    soundfile.write(out, audio, RATE, format="WAV", subtype="PCM_16")
    return {
        "audio_base64": base64.b64encode(out.getvalue()).decode(),
        "seconds": round(len(audio) / RATE, 2),
        "characters": len(text),
    }
