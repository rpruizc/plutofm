#!/Users/rudy/radioconda/bin/python
"""Bounded known-creative acoustic matching for PlutoFM bench tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal


MATCH_RATE = 8_000
FRAME_SAMPLES = 512
HOP_SAMPLES = 128
HOP_SECONDS = HOP_SAMPLES / MATCH_RATE
ALGORITHM_VERSION = "rp-logspec-correlation-v1"
DEFAULT_THRESHOLD = 0.65
MIN_REFERENCE_SECONDS = 8.0
MAX_REFERENCE_SECONDS = 180.0
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a"}


class MatcherError(ValueError):
    """Raised when a reference or capture cannot be matched safely."""


@dataclass(frozen=True)
class MatchResult:
    offset_seconds: float
    end_seconds: float
    score: float
    spectral_score: float
    delta_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "offsetSeconds": round(self.offset_seconds, 6),
            "endSeconds": round(self.end_seconds, 6),
            "score": round(self.score, 6),
            "spectralScore": round(self.spectral_score, 6),
            "deltaScore": round(self.delta_score, 6),
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_audio(path: Path, *, ffmpeg_path: str = "ffmpeg") -> np.ndarray:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise MatcherError(f"Audio file does not exist: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise MatcherError("Reference must be WAV, MP3, FLAC, or M4A audio.")
    try:
        completed = subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(MATCH_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
    except FileNotFoundError as error:
        raise MatcherError(f"ffmpeg was not found at {ffmpeg_path}.") from error
    except subprocess.CalledProcessError as error:
        raise MatcherError(
            f"Audio could not be decoded: {path}\n{_ffmpeg_diagnostic(error.stderr)}"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise MatcherError(f"Audio decoding timed out after {error.timeout:g}s: {path}") from error
    audio = np.frombuffer(completed.stdout, dtype="<f4").copy()
    if not np.all(np.isfinite(audio)) or audio.size == 0:
        raise MatcherError("Decoded audio is empty or invalid.")
    return audio


def _ffmpeg_diagnostic(stderr: bytes | str | None) -> str:
    """Keep ffmpeg's own reason visible instead of discarding it."""

    if not stderr:
        return "ffmpeg reported no diagnostic output."
    text = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr
    return text.strip()[:500] or "ffmpeg reported no diagnostic output."


def validate_reference(audio: np.ndarray) -> float:
    duration = audio.size / MATCH_RATE
    if duration < MIN_REFERENCE_SECONDS or duration > MAX_REFERENCE_SECONDS:
        raise MatcherError(
            f"Reference duration must be {MIN_REFERENCE_SECONDS:g}–{MAX_REFERENCE_SECONDS:g} seconds."
        )
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if not math.isfinite(rms) or rms < 1e-4:
        raise MatcherError("Reference audio is silent or too quiet to match.")
    return duration


def _features(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if audio.size < FRAME_SAMPLES:
        raise MatcherError("Audio is too short for acoustic matching.")
    emphasized = signal.lfilter([1.0, -0.97], [1.0], audio).astype(np.float32)
    _, _, spectrum = signal.stft(
        emphasized,
        fs=MATCH_RATE,
        window="hann",
        nperseg=FRAME_SAMPLES,
        noverlap=FRAME_SAMPLES - HOP_SAMPLES,
        nfft=FRAME_SAMPLES,
        boundary=None,
        padded=False,
    )
    # Keep roughly 250 Hz–3.75 kHz, then pool neighboring bins so broadcast
    # codec artifacts do not dominate individual FFT bins.
    magnitude = np.log1p(np.abs(spectrum[16:241].T) * 40.0)
    pooled_width = 5
    usable = (magnitude.shape[1] // pooled_width) * pooled_width
    magnitude = magnitude[:, :usable].reshape(magnitude.shape[0], -1, pooled_width).mean(axis=2)
    magnitude -= magnitude.mean(axis=1, keepdims=True)
    magnitude /= np.maximum(np.linalg.norm(magnitude, axis=1, keepdims=True), 1e-8)
    delta = np.diff(magnitude, axis=0, prepend=magnitude[:1])
    delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-8)
    return magnitude.astype(np.float32), delta.astype(np.float32)


def _correlation_series(live: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    live_spectral, live_delta = _features(live)
    reference_spectral, reference_delta = _features(reference)
    reference_frames = reference_spectral.shape[0]
    if live_spectral.shape[0] < reference_frames:
        return np.empty(0), np.empty(0), np.empty(0)
    spectral = sum(
        signal.correlate(live_spectral[:, band], reference_spectral[:, band], mode="valid", method="fft")
        for band in range(reference_spectral.shape[1])
    ) / reference_frames
    delta = sum(
        signal.correlate(live_delta[:, band], reference_delta[:, band], mode="valid", method="fft")
        for band in range(reference_delta.shape[1])
    ) / reference_frames
    combined = 0.55 * spectral + 0.45 * delta
    return combined, spectral, delta


def find_matches(
    live: np.ndarray,
    reference: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    max_matches: int = 20,
) -> list[MatchResult]:
    if not 0.0 < threshold <= 1.0:
        raise MatcherError("Match threshold must be between 0 and 1.")
    scores, spectral_scores, delta_scores = _correlation_series(live, reference)
    if not scores.size:
        return []
    if scores.size == 1:
        if float(scores[0]) < threshold:
            return []
        duration = reference.size / MATCH_RATE
        return [
            MatchResult(
                offset_seconds=0.0,
                end_seconds=duration,
                score=float(scores[0]),
                spectral_score=float(spectral_scores[0]),
                delta_score=float(delta_scores[0]),
            )
        ]
    distance_frames = max(1, int((reference.size / MATCH_RATE) * 0.8 / HOP_SECONDS))
    peaks, _properties = signal.find_peaks(scores, height=threshold, distance=distance_frames)
    candidates = set(int(index) for index in peaks)
    if float(scores[0]) >= threshold:
        candidates.add(0)
    if float(scores[-1]) >= threshold:
        candidates.add(scores.size - 1)
    ranked: list[int] = []
    for index in sorted(candidates, key=lambda candidate: float(scores[candidate]), reverse=True):
        if all(abs(index - accepted) >= distance_frames for accepted in ranked):
            ranked.append(index)
        if len(ranked) >= max_matches:
            break
    duration = reference.size / MATCH_RATE
    return sorted(
        (
            MatchResult(
                offset_seconds=float(index * HOP_SECONDS),
                end_seconds=float(index * HOP_SECONDS + duration),
                score=float(scores[index]),
                spectral_score=float(spectral_scores[index]),
                delta_score=float(delta_scores[index]),
            )
            for index in ranked
        ),
        key=lambda result: result.offset_seconds,
    )


def write_pcm16_wav(path: Path, audio: np.ndarray, *, sample_rate: int = MATCH_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bounded = np.clip(audio, -1.0, 1.0)
    pcm = np.round(bounded * 32767.0).astype("<i2")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with wave.open(str(temporary), "wb") as destination:
            destination.setnchannels(1)
            destination.setsampwidth(2)
            destination.setframerate(sample_rate)
            destination.writeframes(pcm.tobytes())
        temporary.replace(path)
    except BaseException:
        # A half-written temporary file must never be mistaken for evidence.
        try:
            temporary.unlink(missing_ok=True)
        except OSError as cleanup_error:
            print(
                f"matcher: incomplete {temporary} could not be removed: {cleanup_error}",
                file=sys.stderr,
            )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Find a known creative inside recorded FM audio")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        reference = decode_audio(args.reference)
        reference_duration = validate_reference(reference)
        capture = decode_audio(args.capture)
        matches = find_matches(capture, reference, threshold=args.threshold)
        payload = {
            "algorithm": ALGORITHM_VERSION,
            "threshold": args.threshold,
            "reference": {
                "path": str(args.reference.expanduser().resolve()),
                "sha256": sha256_file(args.reference.expanduser().resolve()),
                "durationSeconds": round(reference_duration, 6),
            },
            "capture": {
                "path": str(args.capture.expanduser().resolve()),
                "sha256": sha256_file(args.capture.expanduser().resolve()),
                "durationSeconds": round(capture.size / MATCH_RATE, 6),
            },
            "matches": [match.to_dict() for match in matches],
        }
    except MatcherError as error:
        print(f"matcher: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"matcher: audio file could not be read: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2))
    elif matches:
        for match in matches:
            print(f"match={match.offset_seconds:.3f}s score={match.score:.3f}")
    else:
        print("no_match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
