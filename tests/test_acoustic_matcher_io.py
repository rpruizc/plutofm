from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from acoustic_matcher import (  # noqa: E402
    ALGORITHM_VERSION,
    DEFAULT_THRESHOLD,
    MATCH_RATE,
    MatcherError,
    MatchResult,
    decode_audio,
    find_matches,
    main,
    sha256_file,
    validate_reference,
    write_pcm16_wav,
)
from test_acoustic_matcher import program_audio  # noqa: E402


class TemporaryDirectoryCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)


class Sha256FileTests(TemporaryDirectoryCase):
    def test_hash_matches_hashlib_across_read_chunks(self) -> None:
        payload = bytes(range(256)) * 12_000
        path = self.root / "capture.bin"
        path.write_bytes(payload)

        self.assertGreater(path.stat().st_size, 1024 * 1024)
        self.assertEqual(sha256_file(path), hashlib.sha256(payload).hexdigest())

    def test_empty_file_hash(self) -> None:
        path = self.root / "empty.bin"
        path.write_bytes(b"")

        self.assertEqual(sha256_file(path), hashlib.sha256(b"").hexdigest())


class WritePcm16WavTests(TemporaryDirectoryCase):
    def read_wav(self, path: Path) -> tuple[int, np.ndarray]:
        with wave.open(str(path), "rb") as source:
            self.assertEqual(source.getnchannels(), 1)
            self.assertEqual(source.getsampwidth(), 2)
            frames = source.readframes(source.getnframes())
            return source.getframerate(), np.frombuffer(frames, dtype="<i2")

    def test_creates_parents_and_round_trips_samples(self) -> None:
        path = self.root / "detections" / "candidate.wav"
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)

        write_pcm16_wav(path, audio)

        sample_rate, pcm = self.read_wav(path)
        self.assertEqual(sample_rate, MATCH_RATE)
        np.testing.assert_array_equal(pcm, np.array([0, 16384, -16384, 32767, -32767], dtype="<i2"))
        self.assertEqual([item.name for item in path.parent.iterdir()], ["candidate.wav"])

    def test_out_of_range_samples_are_clipped(self) -> None:
        path = self.root / "clipped.wav"

        write_pcm16_wav(path, np.array([4.0, -4.0], dtype=np.float32))

        _sample_rate, pcm = self.read_wav(path)
        np.testing.assert_array_equal(pcm, np.array([32767, -32767], dtype="<i2"))

    def test_custom_sample_rate_and_replacement_of_existing_file(self) -> None:
        path = self.root / "evidence.wav"
        write_pcm16_wav(path, np.zeros(4, dtype=np.float32), sample_rate=48_000)
        write_pcm16_wav(path, np.ones(2, dtype=np.float32), sample_rate=48_000)

        sample_rate, pcm = self.read_wav(path)
        self.assertEqual(sample_rate, 48_000)
        self.assertEqual(pcm.size, 2)


class DecodeAudioTests(TemporaryDirectoryCase):
    def test_missing_file(self) -> None:
        with self.assertRaisesRegex(MatcherError, "does not exist"):
            decode_audio(self.root / "absent.wav")

    def test_unsupported_extension(self) -> None:
        path = self.root / "reference.ogg"
        path.write_bytes(b"not audio")

        with self.assertRaisesRegex(MatcherError, "WAV, MP3, FLAC, or M4A"):
            decode_audio(path)

    def test_missing_ffmpeg(self) -> None:
        path = self.root / "reference.wav"
        write_pcm16_wav(path, np.zeros(MATCH_RATE, dtype=np.float32))

        with self.assertRaisesRegex(MatcherError, "ffmpeg was not found"):
            decode_audio(path, ffmpeg_path=str(self.root / "no-such-ffmpeg"))

    def test_undecodable_payload(self) -> None:
        path = self.root / "broken.wav"
        path.write_bytes(b"RIFF not really a wave file")

        with self.assertRaisesRegex(MatcherError, "could not be decoded"):
            decode_audio(path)

    def test_decoder_timeout(self) -> None:
        path = self.root / "slow.wav"
        write_pcm16_wav(path, np.zeros(MATCH_RATE, dtype=np.float32))

        with patch(
            "acoustic_matcher.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ffmpeg", 60),
        ):
            with self.assertRaisesRegex(MatcherError, "could not be decoded"):
                decode_audio(path)

    def test_empty_or_non_finite_decoder_output(self) -> None:
        path = self.root / "silent.wav"
        write_pcm16_wav(path, np.zeros(MATCH_RATE, dtype=np.float32))

        for stdout in (b"", np.array([1.0, np.nan], dtype="<f4").tobytes()):
            with patch("acoustic_matcher.subprocess.run") as run:
                run.return_value.stdout = stdout
                with self.assertRaisesRegex(MatcherError, "empty or invalid"):
                    decode_audio(path)

    def test_decodes_wav_to_mono_match_rate_floats(self) -> None:
        path = self.root / "tone.wav"
        audio = program_audio(1.0, 5)
        write_pcm16_wav(path, audio)

        decoded = decode_audio(path)

        self.assertEqual(decoded.dtype, np.dtype("<f4"))
        self.assertEqual(decoded.size, audio.size)
        np.testing.assert_allclose(decoded, audio, atol=2e-4)


class ValidateReferenceTests(unittest.TestCase):
    def test_accepts_a_bench_length_reference(self) -> None:
        duration = validate_reference(program_audio(9.0, 3))

        self.assertAlmostEqual(duration, 9.0, places=6)

    def test_rejects_references_outside_the_duration_window(self) -> None:
        for seconds in (7.5, 181.0):
            with self.assertRaisesRegex(MatcherError, "duration must be"):
                validate_reference(np.ones(round(seconds * MATCH_RATE), dtype=np.float32) * 0.2)

    def test_rejects_silent_and_non_finite_references(self) -> None:
        silent = np.zeros(9 * MATCH_RATE, dtype=np.float32)
        with self.assertRaisesRegex(MatcherError, "silent or too quiet"):
            validate_reference(silent)

        broken = np.full(9 * MATCH_RATE, np.nan, dtype=np.float32)
        with self.assertRaisesRegex(MatcherError, "silent or too quiet"):
            validate_reference(broken)


class FindMatchesGuardTests(unittest.TestCase):
    def test_rejects_thresholds_outside_the_unit_interval(self) -> None:
        reference = program_audio(9.0, 7)
        for threshold in (0.0, -0.5, 1.5):
            with self.assertRaisesRegex(MatcherError, "between 0 and 1"):
                find_matches(reference, reference, threshold=threshold)

    def test_rejects_audio_shorter_than_one_frame(self) -> None:
        with self.assertRaisesRegex(MatcherError, "too short"):
            find_matches(np.zeros(256, dtype=np.float32), np.zeros(256, dtype=np.float32))

    def test_capture_shorter_than_the_reference_has_no_matches(self) -> None:
        reference = program_audio(9.0, 7)

        self.assertEqual(find_matches(reference[: MATCH_RATE], reference), [])

    def test_max_matches_caps_returned_candidates(self) -> None:
        reference = program_audio(9.0, 7)
        live = np.concatenate([reference, reference, reference])

        matches = find_matches(live, reference, threshold=DEFAULT_THRESHOLD, max_matches=2)

        self.assertEqual(len(matches), 2)


class MatchResultTests(unittest.TestCase):
    def test_to_dict_rounds_and_renames_fields(self) -> None:
        result = MatchResult(
            offset_seconds=1.23456789,
            end_seconds=10.23456789,
            score=0.7654321,
            spectral_score=0.81111119,
            delta_score=0.6999999,
        )

        self.assertEqual(
            result.to_dict(),
            {
                "offsetSeconds": 1.234568,
                "endSeconds": 10.234568,
                "score": 0.765432,
                "spectralScore": 0.811111,
                "deltaScore": 0.7,
            },
        )


class MainCliTests(TemporaryDirectoryCase):
    def setUp(self) -> None:
        super().setUp()
        self.reference_audio = program_audio(9.0, 7)
        self.reference = self.root / "reference.wav"
        write_pcm16_wav(self.reference, self.reference_audio)

    def run_main(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["acoustic_matcher.py", *argv]):
            with patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
                status = main()
        return status, stdout.getvalue(), stderr.getvalue()

    def write_capture(self, name: str, audio: np.ndarray) -> Path:
        path = self.root / name
        write_pcm16_wav(path, audio)
        return path

    def test_json_report_describes_the_embedded_airing(self) -> None:
        capture = self.write_capture(
            "capture.wav",
            np.concatenate([program_audio(2.0, 1), self.reference_audio, program_audio(2.0, 2)]),
        )

        status, stdout, stderr = self.run_main(
            ["--reference", str(self.reference), "--capture", str(capture), "--json"]
        )

        self.assertEqual((status, stderr), (0, ""))
        payload = json.loads(stdout)
        self.assertEqual(payload["algorithm"], ALGORITHM_VERSION)
        self.assertEqual(payload["threshold"], DEFAULT_THRESHOLD)
        self.assertEqual(payload["reference"]["path"], str(self.reference.resolve()))
        self.assertEqual(payload["reference"]["sha256"], sha256_file(self.reference))
        self.assertAlmostEqual(payload["reference"]["durationSeconds"], 9.0, places=3)
        self.assertEqual(payload["capture"]["sha256"], sha256_file(capture))
        self.assertAlmostEqual(payload["capture"]["durationSeconds"], 13.0, places=3)
        self.assertEqual(len(payload["matches"]), 1)
        self.assertAlmostEqual(payload["matches"][0]["offsetSeconds"], 2.0, delta=0.05)

    def test_text_report_lists_one_line_per_match(self) -> None:
        capture = self.write_capture(
            "capture.wav",
            np.concatenate([program_audio(2.0, 1), self.reference_audio]),
        )

        status, stdout, _stderr = self.run_main(
            ["--reference", str(self.reference), "--capture", str(capture)]
        )

        self.assertEqual(status, 0)
        self.assertEqual(len(stdout.splitlines()), 1)
        self.assertRegex(stdout, r"^match=2\.0\d\ds score=0\.\d{3}\n$")

    def test_absence_is_reported_without_failing(self) -> None:
        capture = self.write_capture("capture.wav", program_audio(20.0, 99))

        status, stdout, _stderr = self.run_main(
            ["--reference", str(self.reference), "--capture", str(capture)]
        )

        self.assertEqual((status, stdout), (0, "no_match\n"))

    def test_threshold_override_is_reported_in_json(self) -> None:
        capture = self.write_capture("capture.wav", program_audio(20.0, 99))

        status, stdout, _stderr = self.run_main(
            [
                "--reference",
                str(self.reference),
                "--capture",
                str(capture),
                "--threshold",
                "0.95",
                "--json",
            ]
        )

        self.assertEqual(status, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["threshold"], 0.95)
        self.assertEqual(payload["matches"], [])

    def test_matcher_errors_exit_with_status_two(self) -> None:
        short_reference = self.root / "short.wav"
        write_pcm16_wav(short_reference, program_audio(2.0, 4))
        capture = self.write_capture("capture.wav", program_audio(20.0, 5))

        status, stdout, stderr = self.run_main(
            ["--reference", str(short_reference), "--capture", str(capture)]
        )

        self.assertEqual((status, stdout), (2, ""))
        self.assertIn("matcher: Reference duration must be", stderr)

    def test_missing_capture_exits_with_status_two(self) -> None:
        status, _stdout, stderr = self.run_main(
            ["--reference", str(self.reference), "--capture", str(self.root / "absent.wav")]
        )

        self.assertEqual(status, 2)
        self.assertIn("matcher: Audio file does not exist", stderr)


if __name__ == "__main__":
    unittest.main()
