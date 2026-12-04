# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Beam-search throughput for Whisper on public LibriSpeech audio.

Serves nothing by itself. Start vLLM, then point this script at it. The
audio is LibriSpeech test-clean from OpenSLR (public domain / CC-BY). The
script builds ~30s chunks from whole utterances and reports, for concurrency
1/4/8/16 at beam width 2:

* x-realtime: seconds of audio divided by the wall time of the batch
* p50 and p95 request latency
* corpus WER against the LibriSpeech transcripts

Example, from a machine with an A100, after installing this checkout against
the 9bf3920 nightly wheel::

    VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
    uv pip install -r requirements/test/cuda.in soundfile
    vllm serve openai/whisper-large-v3 \\
        --beam-search-impl engine \\
        --max-num-seqs 64 \\
        --max-logprobs 32 \\
        --no-async-scheduling \\
        --max-model-len 448
    python benchmarks/whisper_beam_search.py --base-url http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
CHUNK_SECONDS = 30.0
SAMPLE_RATE = 16000
CONCURRENCY = (1, 4, 8, 16)


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _read_wav(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        count = handle.getnframes()
        width = handle.getsampwidth()
        raw = handle.readframes(count)
    if width != 2:
        raise ValueError(f"{path} is not 16-bit PCM")
    samples = [
        int.from_bytes(raw[i : i + 2], "little", signed=True) / 32768.0
        for i in range(0, len(raw), 2)
    ]
    return samples, rate


def _write_wav(path: Path, samples: list[float], rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = bytearray()
        for sample in samples:
            clipped = max(-1.0, min(1.0, sample))
            frames += int(clipped * 32767).to_bytes(2, "little", signed=True)
        handle.writeframes(frames)


def _resample(samples: list[float], src_rate: int, dst_rate: int) -> list[float]:
    if src_rate == dst_rate:
        return samples
    if not samples:
        return []
    duration = len(samples) / src_rate
    dst_len = int(duration * dst_rate)
    out = []
    for i in range(dst_len):
        pos = i * src_rate / dst_rate
        left = int(pos)
        right = min(left + 1, len(samples) - 1)
        frac = pos - left
        out.append(samples[left] * (1 - frac) + samples[right] * frac)
    return out


def _flac_to_wav(src: Path, dest: Path) -> None:
    """Decode FLAC with the stdlib-free `soundfile` if ffmpeg is absent."""
    if dest.exists():
        return
    import soundfile as sf

    data, rate = sf.read(str(src), dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    _write_wav(dest, [float(x) for x in data], int(rate))


def _load_utterances(root: Path) -> list[tuple[Path, str]]:
    utterances: list[tuple[Path, str]] = []
    for trans in sorted(root.rglob("*.trans.txt")):
        lines = trans.read_text().splitlines()
        for line in lines:
            utt_id, _, text = line.partition(" ")
            flac = trans.parent / f"{utt_id}.flac"
            if flac.exists():
                utterances.append((flac, text))
    return utterances


def _build_chunks(
    cache: Path, utterances: list[tuple[Path, str]], limit: int
) -> list[dict]:
    chunks = []
    samples: list[float] = []
    words: list[str] = []
    target = int(CHUNK_SECONDS * SAMPLE_RATE)
    wav_dir = cache / "chunks"
    for flac, text in utterances:
        wav = cache / "wav" / (flac.stem + ".wav")
        _flac_to_wav(flac, wav)
        audio, rate = _read_wav(wav)
        audio = _resample(audio, rate, SAMPLE_RATE)
        if len(samples) + len(audio) > target and samples:
            path = wav_dir / f"chunk_{len(chunks):03d}.wav"
            _write_wav(path, samples, SAMPLE_RATE)
            chunks.append(
                {
                    "path": path,
                    "seconds": len(samples) / SAMPLE_RATE,
                    "text": " ".join(words),
                }
            )
            samples = []
            words = []
            if len(chunks) >= limit:
                break
        if len(audio) >= target:
            path = wav_dir / f"chunk_{len(chunks):03d}.wav"
            _write_wav(path, audio[:target], SAMPLE_RATE)
            chunks.append(
                {
                    "path": path,
                    "seconds": CHUNK_SECONDS,
                    "text": text,
                }
            )
            if len(chunks) >= limit:
                break
            continue
        samples.extend(audio)
        words.append(text)
    if samples and len(chunks) < limit:
        path = wav_dir / f"chunk_{len(chunks):03d}.wav"
        _write_wav(path, samples, SAMPLE_RATE)
        chunks.append(
            {
                "path": path,
                "seconds": len(samples) / SAMPLE_RATE,
                "text": " ".join(words),
            }
        )
    return chunks


def _normalize(text: str) -> list[str]:
    cleaned = []
    for char in text.lower():
        cleaned.append(char if char.isalnum() or char.isspace() else " ")
    return "".join(cleaned).split()


def _edit_distance(left: list[str], right: list[str]) -> int:
    if not left:
        return len(right)
    prev = list(range(len(right) + 1))
    for i, token in enumerate(left, start=1):
        cur = [i]
        for j, other in enumerate(right, start=1):
            cur.append(
                min(
                    prev[j] + 1,
                    cur[j - 1] + 1,
                    prev[j - 1] + (token != other),
                )
            )
        prev = cur
    return prev[-1]


def _transcribe(
    base_url: str, model: str, chunk: dict, beam_width: int
) -> tuple[str, float]:
    boundary = "----vllmbeam"
    body = bytearray()

    def field(name: str, value: str) -> None:
        body.extend(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
            f"{value}\r\n".encode()
        )

    field("model", model)
    field("response_format", "json")
    field("language", "en")
    field("temperature", "0")
    field("use_beam_search", "true" if beam_width > 1 else "false")
    if beam_width > 1:
        field("n", str(beam_width))
    audio = chunk["path"].read_bytes()
    body.extend(
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; '
            f'filename="{chunk["path"].name}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
    )
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        base_url.rstrip("/") + "/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.loads(response.read().decode())
    return str(payload.get("text", "")), time.perf_counter() - started


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def _run_level(base_url, model, chunks, concurrency, beam_width) -> dict:
    work = [chunks[i % len(chunks)] for i in range(concurrency)]
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda chunk: _transcribe(base_url, model, chunk, beam_width),
                work,
            )
        )
    wall = time.perf_counter() - started
    latencies = [item[1] for item in results]
    errors = 0
    refs = 0
    for chunk, (text, _) in zip(work, results):
        ref = _normalize(chunk["text"])
        hyp = _normalize(text)
        errors += _edit_distance(ref, hyp)
        refs += len(ref)
    audio = sum(chunk["seconds"] for chunk in work)
    return {
        "concurrency": concurrency,
        "beam_width": beam_width,
        "audio_s": round(audio, 2),
        "wall_s": round(wall, 3),
        "x_realtime": round(audio / wall, 3) if wall else None,
        "p50_s": round(_percentile(latencies, 50), 3),
        "p95_s": round(_percentile(latencies, 95), 3),
        "wer": round(errors / refs, 4) if refs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible base, including /v1",
    )
    parser.add_argument("--model", default="openai/whisper-large-v3")
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument(
        "--chunks", type=int, default=16, help="How many ~30s chunks to build"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "vllm-whisper-beam",
    )
    args = parser.parse_args()

    archive = args.cache / "test-clean.tar.gz"
    extracted = args.cache / "LibriSpeech" / "test-clean"
    _download(LIBRISPEECH_URL, archive)
    if not extracted.exists():
        print(f"extracting {archive}")
        with tarfile.open(archive) as tar:
            tar.extractall(args.cache)
    utterances = _load_utterances(extracted)
    if not utterances:
        raise SystemExit(f"no LibriSpeech utterances under {extracted}")
    chunks = _build_chunks(args.cache, utterances, args.chunks)
    print(f"{len(chunks)} chunks, {sum(c['seconds'] for c in chunks):.1f}s of audio")
    rows = [
        _run_level(args.base_url, args.model, chunks, n, args.beam_width)
        for n in CONCURRENCY
    ]
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
