from __future__ import annotations

import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from acoustic_matcher import (  # noqa: E402
    DEFAULT_THRESHOLD,
    MATCH_RATE,
    MatcherError,
    decode_audio,
    find_matches,
    write_pcm16_wav,
)


def program_audio(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample_count = round(seconds * MATCH_RATE)
    time = np.arange(sample_count, dtype=np.float32) / MATCH_RATE
    carrier = (
        0.16 * np.sin(2 * np.pi * (183 + 11 * np.sin(2 * np.pi * 0.17 * time)) * time)
        + 0.09 * np.sin(2 * np.pi * 631 * time)
        + 0.05 * np.sin(2 * np.pi * 1379 * time)
    )
    envelope = 0.5 + 0.5 * np.square(np.sin(2 * np.pi * 2.7 * time))
    return (carrier * envelope + rng.normal(0, 0.035, sample_count)).astype(np.float32)


class AcousticMatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = program_audio(9.0, 7)

    def test_finds_one_embedded_reference_without_duplicates(self) -> None:
        live = np.concatenate([program_audio(3.0, 1), self.reference, program_audio(4.0, 2)])
        matches = find_matches(live, self.reference, threshold=DEFAULT_THRESHOLD)
        self.assertEqual(len(matches), 1)
        self.assertAlmostEqual(matches[0].offset_seconds, 3.0, delta=0.05)
        self.assertGreater(matches[0].score, DEFAULT_THRESHOLD)

    def test_finds_reference_at_window_boundary(self) -> None:
        matches = find_matches(self.reference, self.reference, threshold=DEFAULT_THRESHOLD)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].offset_seconds, 0.0)

    def test_finds_two_separated_airings(self) -> None:
        live = np.concatenate(
            [
                program_audio(2.0, 1),
                self.reference,
                program_audio(10.0, 2),
                self.reference * 0.55,
                program_audio(2.0, 3),
            ]
        )
        matches = find_matches(live, self.reference, threshold=DEFAULT_THRESHOLD)
        self.assertEqual(len(matches), 2)
        self.assertAlmostEqual(matches[0].offset_seconds, 2.0, delta=0.05)
        self.assertAlmostEqual(matches[1].offset_seconds, 21.0, delta=0.05)

    def test_rejects_unrelated_audio(self) -> None:
        live = program_audio(25.0, 99)
        self.assertEqual(find_matches(live, self.reference, threshold=DEFAULT_THRESHOLD), [])

    def test_handles_gain_and_moderate_noise(self) -> None:
        rng = np.random.default_rng(21)
        noise = rng.normal(0, np.sqrt(np.mean(self.reference**2)) / 10.0, self.reference.size)
        altered = (self.reference * 0.35 + noise).astype(np.float32)
        live = np.concatenate([program_audio(2.0, 3), altered, program_audio(2.0, 4)])
        matches = find_matches(live, self.reference, threshold=DEFAULT_THRESHOLD)
        self.assertEqual(len(matches), 1)
        self.assertAlmostEqual(matches[0].offset_seconds, 2.0, delta=0.05)

    def test_rejects_reversed_reference(self) -> None:
        self.assertEqual(
            find_matches(self.reference[::-1].copy(), self.reference, threshold=DEFAULT_THRESHOLD),
            [],
        )


class MatcherIoSecurityTests(unittest.TestCase):
    def test_decode_audio_restricts_ffmpeg_to_local_files(self) -> None:
        reference = PLUTOFM_ROOT / "4aT.mp3"
        if not reference.is_file():
            self.skipTest("bundled reference audio is unavailable")
        with patch("acoustic_matcher.subprocess.run") as run:
            run.return_value.stdout = np.zeros(MATCH_RATE, dtype="<f4").tobytes()
            decode_audio(reference)
        arguments = run.call_args.args[0]
        self.assertIn("-protocol_whitelist", arguments)
        self.assertEqual(arguments[arguments.index("-protocol_whitelist") + 1], "file")
        self.assertLess(
            arguments.index("-protocol_whitelist"),
            arguments.index("-i"),
            "the whitelist must apply to the input file",
        )

    def test_decode_audio_rejects_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            playlist = Path(directory) / "reference.m3u8"
            playlist.write_text("http://example.invalid/stream.mp3\n", encoding="utf-8")
            with self.assertRaises(MatcherError):
                decode_audio(playlist)

    def test_written_wav_is_private_to_the_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "evidence" / "candidate.wav"
            write_pcm16_wav(destination, np.zeros(MATCH_RATE, dtype=np.float32))
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(destination.parent.stat().st_mode), 0o700)


if __name__ == "__main__":
    unittest.main()
