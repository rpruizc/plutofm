from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from acoustic_matcher import DEFAULT_THRESHOLD, MATCH_RATE, find_matches  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
