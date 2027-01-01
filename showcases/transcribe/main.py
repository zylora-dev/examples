"""Transcription with speaker labels: Whisper large-v3-turbo (MIT) and ECAPA voices (Apache-2.0)."""

import ctypes
import glob
import importlib
import os
import tempfile
import urllib.request

MAX_BYTES = 200 * 1024 * 1024
MAX_SECONDS = 2 * 3600
RATE = 16_000


def _load_cuda_libraries() -> None:
    """faster-whisper needs cuBLAS and cuDNN, which the pip packages ship outside the loader path."""
    for name in ("nvidia.cublas", "nvidia.cudnn"):
        directory = os.path.join(list(importlib.import_module(name).__path__)[0], "lib")
        pending = sorted(glob.glob(os.path.join(directory, "*.so*")))
        for _ in range(2):  # a second pass picks up libraries that depend on later ones
            for library in list(pending):
                try:
                    ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
                    pending.remove(library)
                except OSError:
                    pass


_load_cuda_libraries()

import torch  # noqa: E402
from faster_whisper import WhisperModel, decode_audio  # noqa: E402
from sklearn.cluster import AgglomerativeClustering  # noqa: E402
from speechbrain.inference.speaker import EncoderClassifier  # noqa: E402

# Loaded once per GPU, during the cold start.
WHISPER = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
VOICES = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"}
)


def _download(url: str, path: str) -> None:
    if not url.startswith(("https://", "http://")):
        raise ValueError("url must start with http:// or https://")
    request = urllib.request.Request(url, headers={"User-Agent": "zylora-transcribe"})
    with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as out:
        size = 0
        while block := response.read(1 << 20):
            size += len(block)
            if size > MAX_BYTES:
                raise ValueError("the file is larger than 200 MB")
            out.write(block)


def _speakers(audio, segments: list, wanted: int | None) -> list[str]:
    """One label per segment: segments whose voices are close share a label."""
    long_enough = [i for i, s in enumerate(segments) if s["end"] - s["start"] >= 0.6]
    labels: list = [None] * len(segments)
    if len(long_enough) >= 2:
        vectors = []
        for i in long_enough:
            clip = audio[int(segments[i]["start"] * RATE) : int(segments[i]["end"] * RATE)]
            with torch.no_grad():
                vector = VOICES.encode_batch(torch.from_numpy(clip).unsqueeze(0))
            vectors.append(torch.nn.functional.normalize(vector.flatten(), dim=0).cpu().numpy())
        clusters = AgglomerativeClustering(
            n_clusters=min(wanted, len(vectors)) if wanted else None,
            distance_threshold=None if wanted else 0.75,
            metric="cosine",
            linkage="average",
        ).fit_predict(vectors)
        for i, cluster in zip(long_enough, clusters):
            labels[i] = int(cluster)
    # A very short turn takes its neighbour's voice.
    previous = next((x for x in labels if x is not None), 0)
    order: dict[int, str] = {}
    named = []
    for label in labels:
        previous = previous if label is None else label
        named.append(order.setdefault(previous, f"SPEAKER_{len(order) + 1}"))
    return named


def handler(url: str, language: str | None = None, speakers: int | None = None) -> dict:
    with tempfile.NamedTemporaryFile() as file:
        _download(url, file.name)
        audio = decode_audio(file.name, sampling_rate=RATE)
    duration = len(audio) / RATE
    if duration > MAX_SECONDS:
        raise ValueError("the recording is longer than two hours")
    found, info = WHISPER.transcribe(audio, language=language, vad_filter=True)
    segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in found]
    for segment, speaker in zip(segments, _speakers(audio, segments, speakers)):
        segment["speaker"] = speaker
    return {
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "language": info.language,
        "duration_seconds": int(duration) + 1,
    }
