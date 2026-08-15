from __future__ import annotations

import json
import queue
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from plutofm import (  # noqa: E402
    DEFAULT_MEMORIES,
    DEFAULT_SCAN_THRESHOLD_DBFS,
    DEFAULT_STATION,
    LiveAudioTap,
    MEMORY_SLOT_COUNT,
    load_memory_file,
    parse_args,
    receiver_metadata,
    save_memory_file,
    station_label,
)


class MemoryFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "state" / "memories.json"

    def test_missing_file_falls_back_to_isolated_presets(self) -> None:
        memories = load_memory_file(self.path)
        self.assertEqual(memories, list(DEFAULT_MEMORIES))

        first = memories[0]
        assert first is not None
        first["label"] = "MUTATED"
        self.assertNotEqual(DEFAULT_MEMORIES[0]["label"], "MUTATED")
        self.assertNotEqual(load_memory_file(self.path)[0], first)

    def test_unreadable_and_unshaped_payloads_fall_back_to_presets(self) -> None:
        for payload in ("{not json", "[]", '"memories"', "null"):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(payload, encoding="utf-8")
            self.assertEqual(load_memory_file(self.path), list(DEFAULT_MEMORIES), payload)

    def test_valid_slots_are_normalized_and_invalid_slots_are_cleared(self) -> None:
        save_memory_file(
            self.path,
            [
                {"label": "  OPUS RADIO STATION  ", "frequency_mhz": 102.13},
                None,
                {"label": "   ", "frequency_mhz": 98.1},
                {"label": "TOO LOW", "frequency_mhz": 80.0},
                {"label": "NO FREQUENCY"},
                {"label": "NOT A NUMBER", "frequency_mhz": "abc"},
                {"label": "SEVENTH SLOT", "frequency_mhz": 106.9},
            ],
        )

        memories = load_memory_file(self.path)

        self.assertEqual(len(memories), MEMORY_SLOT_COUNT)
        self.assertEqual(memories[0], {"label": "OPUS RADIO S", "frequency_mhz": 102.1})
        self.assertIsNone(memories[1])
        self.assertEqual(memories[2], {"label": "FM", "frequency_mhz": 98.1})
        self.assertIsNone(memories[3])
        self.assertIsNone(memories[4])
        self.assertIsNone(memories[5])

    def test_band_edges_are_kept(self) -> None:
        save_memory_file(
            self.path,
            [
                {"label": "LOW", "frequency_mhz": 87.5},
                {"label": "HIGH", "frequency_mhz": 107.9},
                {"label": "ABOVE", "frequency_mhz": 108.1},
                None,
                None,
                None,
            ],
        )

        memories = load_memory_file(self.path)

        self.assertEqual(memories[0], {"label": "LOW", "frequency_mhz": 87.5})
        self.assertEqual(memories[1], {"label": "HIGH", "frequency_mhz": 107.9})
        self.assertIsNone(memories[2])

    def test_save_creates_parents_and_leaves_no_temporary_file(self) -> None:
        memories: list[dict[str, object] | None] = [None] * MEMORY_SLOT_COUNT
        memories[4] = {"label": "D99", "frequency_mhz": 98.9}

        save_memory_file(self.path, memories)

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 1)
        self.assertEqual(payload["memories"], memories)
        self.assertEqual(sorted(item.name for item in self.path.parent.iterdir()), ["memories.json"])

    def test_save_replaces_an_existing_file(self) -> None:
        save_memory_file(self.path, list(DEFAULT_MEMORIES))
        replacement: list[dict[str, object] | None] = [None] * MEMORY_SLOT_COUNT

        save_memory_file(self.path, replacement)

        self.assertEqual(load_memory_file(self.path), replacement)


class StationLabelTests(unittest.TestCase):
    def test_known_station_within_tolerance(self) -> None:
        self.assertEqual(station_label(102.1), "OPUS")
        self.assertEqual(station_label(102.14), "OPUS")

    def test_unknown_station_outside_tolerance(self) -> None:
        self.assertEqual(station_label(102.2), "FM")
        self.assertEqual(station_label(88.1), "FM")


class ReceiverMetadataTests(unittest.TestCase):
    def test_parses_serial_and_firmware_and_ignores_other_lines(self) -> None:
        with patch("plutofm.subprocess.run") as run:
            run.return_value.stdout = (
                "IIO context has 9 attributes:\n"
                "\thw_serial: DEVICE-123 \n"
                "\tfw_version: v0.39\n"
                "\tno separator here\n"
            )

            self.assertEqual(receiver_metadata("usb:1.2.3"), ("DEVICE-123", "v0.39"))

        self.assertEqual(run.call_args.args[0], ["iio_info", "-u", "usb:1.2.3"])

    def test_blank_values_are_reported_as_unavailable(self) -> None:
        with patch("plutofm.subprocess.run") as run:
            run.return_value.stdout = "hw_serial:  \nfw_version:\n"

            self.assertEqual(receiver_metadata("ip:192.0.2.1"), ("unavailable", "unavailable"))

    def test_missing_keys_are_reported_as_unavailable(self) -> None:
        with patch("plutofm.subprocess.run") as run:
            run.return_value.stdout = "hw_model: Analog Devices PlutoSDR\n"

            self.assertEqual(receiver_metadata("usb:1.2.3"), ("unavailable", "unavailable"))

    def test_iio_failures_never_invent_identity(self) -> None:
        failures = [
            FileNotFoundError("iio_info"),
            subprocess.CalledProcessError(1, "iio_info"),
            subprocess.TimeoutExpired("iio_info", 10),
        ]
        for failure in failures:
            with patch("plutofm.subprocess.run", side_effect=failure):
                self.assertEqual(receiver_metadata("usb:1.2.3"), ("unavailable", "unavailable"))


class LiveAudioTapTests(unittest.TestCase):
    def test_inactive_tap_consumes_audio_without_queueing(self) -> None:
        audio_queue: queue.Queue = queue.Queue()
        tap = LiveAudioTap(audio_queue)

        self.assertEqual(tap.work([np.zeros(480, dtype=np.float32)], []), 480)

        self.assertTrue(audio_queue.empty())

    def test_full_queue_accounts_for_dropped_samples_without_blocking(self) -> None:
        audio_queue: queue.Queue = queue.Queue(maxsize=1)
        tap = LiveAudioTap(audio_queue)
        tap.nitems_read = lambda _port: 0  # type: ignore[method-assign]
        tap.set_active(True)

        self.assertEqual(tap.work([np.zeros(480, dtype=np.float32)], []), 480)
        self.assertEqual(tap.work([np.zeros(240, dtype=np.float32)], []), 240)

        self.assertEqual(audio_queue.qsize(), 1)
        self.assertEqual(tap.dropped_samples, 240)

    def test_reset_drains_the_queue_and_the_drop_counter(self) -> None:
        audio_queue: queue.Queue = queue.Queue()
        tap = LiveAudioTap(audio_queue)
        audio_queue.put((0, 0.0, np.zeros(4, dtype=np.float32)))
        tap.dropped_samples = 96

        tap.reset()

        self.assertTrue(audio_queue.empty())
        self.assertEqual(tap.dropped_samples, 0)


class ParseArgsTests(unittest.TestCase):
    def test_defaults(self) -> None:
        with patch.object(sys, "argv", ["plutofm.py"]):
            args = parse_args()

        self.assertEqual(args.station, DEFAULT_STATION / 1_000_000)
        self.assertIsNone(args.uri)
        self.assertEqual(args.scan_threshold, DEFAULT_SCAN_THRESHOLD_DBFS)
        self.assertIsNone(args.autoscan)
        self.assertFalse(args.no_audio)
        self.assertIsNone(args.screenshot)
        self.assertIsNone(args.quit_after)

    def test_documented_flags(self) -> None:
        argv = [
            "plutofm.py",
            "--station",
            "102.1",
            "--uri",
            "ip:192.0.2.1",
            "--scan-threshold",
            "-42",
            "--autoscan",
            "backward",
            "--no-audio",
            "--screenshot",
            "shots/live.png",
            "--quit-after",
            "12.5",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_args()

        self.assertEqual(args.station, 102.1)
        self.assertEqual(args.uri, "ip:192.0.2.1")
        self.assertEqual(args.scan_threshold, -42.0)
        self.assertEqual(args.autoscan, "backward")
        self.assertTrue(args.no_audio)
        self.assertEqual(args.screenshot, Path("shots/live.png"))
        self.assertEqual(args.quit_after, 12.5)

    def test_unknown_autoscan_direction_is_rejected(self) -> None:
        with patch.object(sys, "argv", ["plutofm.py", "--autoscan", "sideways"]):
            with patch.object(sys, "stderr", new=open("/dev/null", "w")) as stderr:
                self.addCleanup(stderr.close)
                with self.assertRaises(SystemExit) as caught:
                    parse_args()

        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
