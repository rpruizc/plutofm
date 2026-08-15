from __future__ import annotations

import io
import json
import queue
import stat
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from receiver_core import (  # noqa: E402
    END_OF_AUDIO,
    CommandReader,
    EventEmitter,
    LiveAudioTap,
    PlutoReceiverGraph,
    ReceiverError,
    StopController,
    atomic_write_json,
    resolve_receiver_uri,
    utc_iso,
)


SESSION_ID = str(uuid.UUID(int=7))


class UtcIsoTests(unittest.TestCase):
    def test_epoch_is_rendered_as_millisecond_zulu_time(self) -> None:
        self.assertEqual(utc_iso(0.0), "1970-01-01T00:00:00.000Z")
        self.assertEqual(utc_iso(1_700_000_000.5), "2023-11-14T22:13:20.500Z")

    def test_default_is_the_current_time(self) -> None:
        rendered = utc_iso()

        self.assertTrue(rendered.endswith("Z"))
        self.assertEqual(len(rendered), len("1970-01-01T00:00:00.000Z"))


class AtomicWriteJsonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_creates_private_parents_and_file(self) -> None:
        path = self.root / "spool" / "session.json"

        atomic_write_json(path, {"state": "preliminary"})

        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"state": "preliminary"})
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        self.assertEqual([item.name for item in path.parent.iterdir()], ["session.json"])

    def test_replaces_an_existing_file(self) -> None:
        path = self.root / "session.json"
        atomic_write_json(path, {"sequence": 1})

        atomic_write_json(path, {"sequence": 2})

        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"sequence": 2})

    def test_unserializable_payload_leaves_no_temporary_file(self) -> None:
        path = self.root / "session.json"

        with self.assertRaises(ValueError):
            atomic_write_json(path, {"score": float("nan")})

        self.assertFalse(path.exists())
        self.assertEqual(list(self.root.iterdir()), [])


class EventEmitterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stream = io.StringIO()
        self.emitter = EventEmitter(self.stream, SESSION_ID)

    def test_unsupported_event_type_is_rejected_without_writing(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported receiver event type"):
            self.emitter.emit("promoted")

        self.assertEqual(self.stream.getvalue(), "")
        self.assertEqual(self.emitter.sequence, 0)

    def test_reserved_envelope_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"reserved keys: \['seq', 'sessionId'\]"):
            self.emitter.emit("heartbeat", {"seq": 4, "sessionId": "other", "code": "x"})

        self.assertEqual(self.stream.getvalue(), "")

    def test_sequence_advances_once_per_event(self) -> None:
        self.assertEqual(self.emitter.emit("prepared"), 1)
        self.assertEqual(self.emitter.emit("listening", {"firstAudioAt": None}), 2)
        self.assertEqual(self.emitter.sequence, 2)

        lines = self.stream.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        second = json.loads(lines[1])
        self.assertEqual(second["sessionId"], SESSION_ID)
        self.assertEqual(second["seq"], 2)
        self.assertEqual(second["type"], "listening")
        self.assertIsNone(second["firstAudioAt"])


class LiveAudioTapTests(unittest.TestCase):
    def test_reset_drains_pending_audio_and_drop_counters(self) -> None:
        audio_queue: queue.Queue = queue.Queue()
        tap = LiveAudioTap(audio_queue)
        audio_queue.put((0, 0.0, np.zeros(4, dtype=np.float32)))
        tap.dropped_samples = 12

        tap.reset()

        self.assertTrue(audio_queue.empty())
        self.assertEqual(tap.dropped_samples, 0)

    def test_drop_watermark_reports_each_loss_once(self) -> None:
        tap = LiveAudioTap(queue.Queue(maxsize=1))
        tap.dropped_samples = 480

        self.assertEqual(tap.take_unreported_dropped_samples(), (480, 480))
        self.assertEqual(tap.take_unreported_dropped_samples(), (480, 0))

        tap.dropped_samples = 960
        self.assertEqual(tap.take_unreported_dropped_samples(), (960, 480))

    def test_inactive_tap_consumes_audio_without_queueing(self) -> None:
        audio_queue: queue.Queue = queue.Queue()
        tap = LiveAudioTap(audio_queue)
        samples = np.ones(320, dtype=np.float32)

        self.assertEqual(tap.work([samples], []), 320)
        self.assertTrue(audio_queue.empty())


class StopControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.audio_queue: queue.Queue = queue.Queue()
        self.tap = LiveAudioTap(self.audio_queue)
        self.controller = StopController(tap=self.tap, audio_queue=self.audio_queue)

    def wait_for_end_marker(self) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not self.controller.end_enqueued:
            time.sleep(0.005)
        self.assertTrue(self.controller.end_enqueued)

    def test_first_stop_owns_the_reason_and_appends_the_tail_marker(self) -> None:
        self.tap.set_active(True)

        self.assertTrue(self.controller.request_stop("controller-stop"))

        self.wait_for_end_marker()
        self.assertTrue(self.controller.requested)
        self.assertEqual(self.controller.reason, "controller-stop")
        self.assertIsNotNone(self.controller.requested_at)
        self.assertIsNone(self.controller.fatal_error)
        self.assertFalse(self.tap.active)
        self.assertIs(self.audio_queue.get_nowait(), END_OF_AUDIO)

    def test_later_signal_escalates_a_graceful_stop_without_restopping(self) -> None:
        self.assertTrue(self.controller.request_stop("controller-stop"))
        self.wait_for_end_marker()

        escalation = ("controller-signal", "Receiver process was terminated by its supervisor.")
        self.assertFalse(self.controller.request_stop("signal-sigterm", fatal_error=escalation))

        self.assertEqual(self.controller.reason, "controller-stop")
        self.assertEqual(self.controller.fatal_error, escalation)
        self.assertEqual(self.audio_queue.qsize(), 1)

    def test_first_fatal_error_is_not_overwritten(self) -> None:
        first = ("controller-eof", "Receiver controller disconnected before requesting stop.")
        self.assertTrue(self.controller.request_stop("protocol-error", fatal_error=first))
        self.wait_for_end_marker()

        self.controller.request_stop("signal-sigint", fatal_error=("controller-signal", "later"))

        self.assertEqual(self.controller.fatal_error, first)


class CommandReaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.audio_queue: queue.Queue = queue.Queue()
        self.tap = LiveAudioTap(self.audio_queue)
        self.controller = StopController(tap=self.tap, audio_queue=self.audio_queue)

    def read_command(self, stream: object) -> StopController:
        CommandReader(stream, SESSION_ID, self.controller).start()  # type: ignore[arg-type]
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not self.controller.requested:
            time.sleep(0.005)
        self.assertTrue(self.controller.requested)
        return self.controller

    def read_line(self, line: str) -> StopController:
        return self.read_command(io.StringIO(line))

    def stop_command(self, **overrides: object) -> str:
        command = {"v": 1, "command": "stop", "sessionId": SESSION_ID, "reason": "operator"}
        command.update(overrides)
        return json.dumps(command) + "\n"

    def test_accepted_stop_command(self) -> None:
        controller = self.read_line(self.stop_command())

        self.assertEqual(controller.reason, "operator")
        self.assertIsNone(controller.fatal_error)

    def test_unreadable_channel_is_fatal(self) -> None:
        class BrokenStream:
            def readline(self, _limit: int) -> str:
                raise OSError("closed")

        controller = self.read_command(BrokenStream())

        self.assertEqual(controller.reason, "protocol-error")
        assert controller.fatal_error is not None
        self.assertEqual(controller.fatal_error[0], "command-channel-read-failed")

    def test_protocol_violations_are_reported_with_stable_codes(self) -> None:
        cases = {
            "controller-eof": "",
            "command-too-large": json.dumps(
                {
                    "v": 1,
                    "command": "stop",
                    "sessionId": SESSION_ID,
                    "reason": "a" * 4_096,
                }
            )
            + "\n",
            "invalid-command-json": "{not json}\n",
            "invalid-command-shape": json.dumps({"v": 1, "command": "stop"}) + "\n",
            "invalid-command-version": self.stop_command(v=2),
            "invalid-command-name": self.stop_command(command="retune"),
            "command-session-mismatch": self.stop_command(sessionId=str(uuid.UUID(int=9))),
            "invalid-command-name-for-bool-version": self.stop_command(v=True),
        }
        for expected_code, line in cases.items():
            with self.subTest(expected_code):
                self.setUp()
                controller = self.read_line(line)
                self.assertEqual(controller.reason, "protocol-error")
                assert controller.fatal_error is not None
                if expected_code == "invalid-command-name-for-bool-version":
                    self.assertEqual(controller.fatal_error[0], "invalid-command-version")
                else:
                    self.assertEqual(controller.fatal_error[0], expected_code)

    def test_invalid_stop_reasons_are_rejected(self) -> None:
        for reason in ("", "a" * 81, "bad reason", "reason\n", 7):
            with self.subTest(reason=reason):
                self.setUp()
                controller = self.read_line(self.stop_command(reason=reason))
                assert controller.fatal_error is not None
                self.assertEqual(controller.fatal_error[0], "invalid-command-reason")


class ResolveReceiverUriTests(unittest.TestCase):
    def test_explicit_uri_skips_discovery(self) -> None:
        with patch("receiver_core.iio.get_pluto_uri") as discover:
            self.assertEqual(resolve_receiver_uri("ip:192.0.2.1"), "ip:192.0.2.1")

        discover.assert_not_called()

    def test_discovered_uri_is_used(self) -> None:
        with patch("receiver_core.iio.get_pluto_uri", return_value="usb:1.4.5"):
            self.assertEqual(resolve_receiver_uri(), "usb:1.4.5")

    def test_missing_receiver_is_a_typed_failure(self) -> None:
        with patch("receiver_core.iio.get_pluto_uri", return_value=""):
            with self.assertRaises(ReceiverError) as caught:
                resolve_receiver_uri()

        self.assertEqual(caught.exception.code, "receiver-unavailable")


class PlutoReceiverGraphTests(unittest.TestCase):
    def test_out_of_band_station_is_rejected_before_touching_hardware(self) -> None:
        tap = LiveAudioTap(queue.Queue())
        with patch("receiver_core.iio.get_pluto_uri") as discover:
            for station_hz in (87_400_000, 108_000_000):
                with self.assertRaises(ReceiverError) as caught:
                    PlutoReceiverGraph(station_hz=station_hz, tap=tap)
                self.assertEqual(caught.exception.code, "invalid-station")

        discover.assert_not_called()


if __name__ == "__main__":
    unittest.main()
