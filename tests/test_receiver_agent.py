from __future__ import annotations

import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from acoustic_matcher import MATCH_RATE, sha256_file, write_pcm16_wav  # noqa: E402
from receiver_agent import AgentConfig, parse_args, receiver_metadata, run_agent  # noqa: E402
from receiver_core import (  # noqa: E402
    AUDIO_RATE,
    END_OF_AUDIO,
    EventEmitter,
    LiveAudioTap,
    LiveMatcher,
    ReceiverError,
    StopController,
)


def program_audio(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sample_count = round(seconds * MATCH_RATE)
    sample_time = np.arange(sample_count, dtype=np.float32) / MATCH_RATE
    carrier = (
        0.16
        * np.sin(
            2
            * np.pi
            * (183 + 11 * np.sin(2 * np.pi * 0.17 * sample_time))
            * sample_time
        )
        + 0.09 * np.sin(2 * np.pi * 631 * sample_time)
        + 0.05 * np.sin(2 * np.pi * 1379 * sample_time)
    )
    envelope = 0.5 + 0.5 * np.square(np.sin(2 * np.pi * 2.7 * sample_time))
    return (
        carrier * envelope + rng.normal(0, 0.035, sample_count)
    ).astype(np.float32)


class FakeAudioGraph:
    def __init__(self, tap: LiveAudioTap, audio: np.ndarray, first_epoch: float) -> None:
        self.tap = tap
        self.audio = audio
        self.first_epoch = first_epoch
        self.started = False
        self.stopped = False
        self.waited = False

    def start(self) -> None:
        self.started = True
        chunk_samples = AUDIO_RATE
        for first_sample in range(0, self.audio.size, chunk_samples):
            samples = self.audio[first_sample : first_sample + chunk_samples]
            self.tap.output_queue.put(
                (
                    first_sample,
                    self.first_epoch + first_sample / AUDIO_RATE,
                    samples,
                )
            )

    def stop(self) -> None:
        self.stopped = True

    def wait(self) -> None:
        self.waited = True


class BlockingCommandStream:
    def __init__(self, line: str) -> None:
        self.line = line
        self.release = threading.Event()

    def readline(self, _limit: int) -> str:
        self.release.wait(timeout=2.0)
        return self.line


class ReceiverAgentTests(unittest.TestCase):
    def make_reference(self, directory: Path, seed: int = 7) -> tuple[Path, np.ndarray]:
        reference = program_audio(9.0, seed)
        reference_path = directory / "reference.wav"
        write_pcm16_wav(reference_path, reference, sample_rate=MATCH_RATE)
        return reference_path, reference

    def make_config(self, directory: Path, reference_path: Path) -> AgentConfig:
        return AgentConfig(
            protocol="rp-receiver-v1",
            session_id=str(uuid.uuid4()),
            station_hz=106_900_000,
            reference_path=reference_path,
            reference_sha256=sha256_file(reference_path),
            spool_dir=directory / "spool",
        )

    def test_event_emitter_enforces_envelope_and_sequence(self) -> None:
        output = io.StringIO()
        session_id = str(uuid.uuid4())
        emitter = EventEmitter(output, session_id)

        self.assertEqual(emitter.emit("prepared", {"stationFrequencyHz": 106_900_000}), 1)
        self.assertEqual(emitter.emit("heartbeat", {"listenedSeconds": 5.0}), 2)

        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([event["seq"] for event in events], [1, 2])
        self.assertTrue(all(event["v"] == 1 for event in events))
        self.assertTrue(all(event["sessionId"] == session_id for event in events))
        self.assertTrue(all(event["at"].endswith("Z") for event in events))

    def test_receiver_metadata_uses_radioconda_iio_info(self) -> None:
        with patch("receiver_agent.subprocess.run") as run:
            run.return_value.stdout = "hw_serial: DEVICE-123\nfw_version: v0.39\n"

            metadata = receiver_metadata("usb:1.2.3")

        expected_executable = Path(sys.executable).resolve().with_name("iio_info")
        self.assertTrue(expected_executable.is_file())
        self.assertEqual(run.call_args.args[0], [str(expected_executable), "-u", "usb:1.2.3"])
        self.assertEqual(metadata["connection"], "usb")
        self.assertEqual(metadata["serial"], "DEVICE-123")
        self.assertEqual(metadata["firmwareVersion"], "v0.39")

    def test_stop_marker_cannot_overtake_inflight_audio(self) -> None:
        class GatedQueue(queue.Queue):
            def __init__(self) -> None:
                super().__init__()
                self.audio_entered = threading.Event()
                self.allow_audio = threading.Event()

            def put_nowait(self, item: object) -> None:
                if item is not END_OF_AUDIO:
                    self.audio_entered.set()
                    self.allow_audio.wait(timeout=1.0)
                super().put_nowait(item)

        audio_queue = GatedQueue()
        tap = LiveAudioTap(audio_queue)
        tap.nitems_read = lambda _port: 0  # type: ignore[method-assign]
        tap.set_active(True)
        controller = StopController(tap=tap, audio_queue=audio_queue)
        producer = threading.Thread(
            target=lambda: tap.work([np.ones(480, dtype=np.float32)], [])
        )
        producer.start()
        self.assertTrue(audio_queue.audio_entered.wait(timeout=1.0))

        stopper = threading.Thread(target=lambda: controller.request_stop("user"))
        stopper.start()
        audio_queue.allow_audio.set()
        producer.join(timeout=1.0)
        stopper.join(timeout=1.0)

        first = audio_queue.get(timeout=1.0)
        second = audio_queue.get(timeout=1.0)
        self.assertIsInstance(first, tuple)
        self.assertIs(second, END_OF_AUDIO)

    def test_tap_drop_watermark_reports_each_loss_once(self) -> None:
        audio_queue: queue.Queue = queue.Queue(maxsize=1)
        audio_queue.put((0, 0.0, np.zeros(1, dtype=np.float32)))
        tap = LiveAudioTap(audio_queue)
        tap.nitems_read = lambda _port: 0  # type: ignore[method-assign]
        tap.set_active(True)

        tap.work([np.ones(480, dtype=np.float32)], [])
        self.assertEqual(tap.take_unreported_dropped_samples(), (480, 480))
        self.assertEqual(tap.take_unreported_dropped_samples(), (480, 0))
        tap.work([np.ones(240, dtype=np.float32)], [])
        self.assertEqual(tap.take_unreported_dropped_samples(), (720, 240))

    def test_web_session_stops_after_draining_tail_and_persists_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, reference = self.make_reference(root)
            config = self.make_config(root, reference_path)
            live_8k = np.concatenate(
                [program_audio(2.0, 1), reference, program_audio(1.0, 2)]
            )
            live_48k = np.repeat(live_8k, AUDIO_RATE // MATCH_RATE).astype(np.float32)
            first_epoch = time.time() - 20
            graphs: list[FakeAudioGraph] = []

            commands = BlockingCommandStream(
                json.dumps(
                    {
                        "v": 1,
                        "command": "stop",
                        "sessionId": config.session_id,
                        "reason": "user",
                    }
                )
                + "\n"
            )

            def graph_factory(
                _station_hz: int,
                _uri: str | None,
                tap: LiveAudioTap,
            ) -> FakeAudioGraph:
                graph = FakeAudioGraph(tap, live_48k, first_epoch)
                original_start = graph.start

                def start_and_release_command() -> None:
                    original_start()
                    commands.release.set()

                graph.start = start_and_release_command  # type: ignore[method-assign]
                graphs.append(graph)
                return graph

            output = io.StringIO()

            result = run_agent(
                config,
                event_stream=output,
                command_stream=commands,
                graph_factory=graph_factory,
                audio_timeout_seconds=0.5,
            )

            self.assertEqual(result, 0)
            self.assertEqual(len(graphs), 1)
            self.assertTrue(graphs[0].started)
            self.assertTrue(graphs[0].stopped)
            self.assertTrue(graphs[0].waited)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(events[0]["type"], "prepared")
            self.assertEqual(
                events[0]["receiverMetadata"],
                {
                    "type": "ADALM-Pluto",
                    "connection": "unknown",
                    "serial": None,
                    "firmwareVersion": None,
                },
            )
            self.assertIn("listening", [event["type"] for event in events])
            self.assertIn("heartbeat", [event["type"] for event in events])
            self.assertEqual(events[-1]["type"], "stopped")
            self.assertEqual([event["seq"] for event in events], list(range(1, len(events) + 1)))

            candidates = [event for event in events if event["type"] == "candidate"]
            self.assertEqual(len(candidates), 1)
            candidate = candidates[0]
            self.assertEqual(candidate["state"], "preliminary")
            self.assertEqual(candidate["mediaType"], "audio/wav")
            self.assertEqual(candidate["referenceSha256"], config.reference_sha256)
            self.assertAlmostEqual(
                _parse_utc(candidate["observedAt"]),
                first_epoch + 2.0,
                delta=0.1,
            )
            for key in ("evidenceFile", "sidecarFile"):
                self.assertEqual(Path(candidate[key]).name, candidate[key])
                self.assertNotIn("/", candidate[key])
                self.assertNotIn("\\", candidate[key])
                self.assertTrue((config.spool_dir / candidate[key]).is_file())
            self.assertEqual(
                candidate["evidenceSha256"],
                sha256_file(config.spool_dir / candidate["evidenceFile"]),
            )
            sidecar = json.loads(
                (config.spool_dir / candidate["sidecarFile"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                candidate["sidecarSha256"],
                sha256_file(config.spool_dir / candidate["sidecarFile"]),
            )
            self.assertNotIn("referencePath", sidecar)
            self.assertNotIn("evidencePath", sidecar)
            self.assertFalse(sidecar["absenceInferencePermitted"])

            stopped = events[-1]
            self.assertEqual(stopped["reason"], "user")
            self.assertEqual(Path(stopped["manifestFile"]).name, stopped["manifestFile"])
            manifest_path = config.spool_dir / stopped["manifestFile"]
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(stopped["manifestSha256"], sha256_file(manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["state"], "completed")
            self.assertEqual(manifest["preliminaryCandidateCount"], 1)
            self.assertFalse(manifest["absenceInferencePermitted"])

    def test_wrong_session_stop_is_fatal_and_still_stops_graph(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, _reference = self.make_reference(root, seed=13)
            config = self.make_config(root, reference_path)
            graphs: list[FakeAudioGraph] = []
            commands = BlockingCommandStream(
                json.dumps(
                    {
                        "v": 1,
                        "command": "stop",
                        "sessionId": str(uuid.uuid4()),
                        "reason": "user",
                    }
                )
                + "\n"
            )

            def graph_factory(
                _station_hz: int,
                _uri: str | None,
                tap: LiveAudioTap,
            ) -> FakeAudioGraph:
                graph = FakeAudioGraph(tap, np.empty(0, dtype=np.float32), time.time())
                original_start = graph.start

                def start_and_release_command() -> None:
                    original_start()
                    commands.release.set()

                graph.start = start_and_release_command  # type: ignore[method-assign]
                graphs.append(graph)
                return graph
            output = io.StringIO()

            result = run_agent(
                config,
                event_stream=output,
                command_stream=commands,
                graph_factory=graph_factory,
                audio_timeout_seconds=0.5,
            )

            self.assertEqual(result, 2)
            self.assertTrue(graphs[0].stopped)
            self.assertTrue(graphs[0].waited)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(events[-1]["type"], "fatal")
            self.assertEqual(events[-1]["code"], "command-session-mismatch")

    def test_no_audio_times_out_without_claiming_listening(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, _reference = self.make_reference(root, seed=19)
            config = self.make_config(root, reference_path)
            graphs: list[FakeAudioGraph] = []

            def graph_factory(
                _station_hz: int,
                _uri: str | None,
                tap: LiveAudioTap,
            ) -> FakeAudioGraph:
                graph = FakeAudioGraph(tap, np.empty(0, dtype=np.float32), time.time())
                graphs.append(graph)
                return graph

            output = io.StringIO()
            result = run_agent(
                config,
                event_stream=output,
                command_stream=None,
                graph_factory=graph_factory,
                audio_timeout_seconds=0.05,
            )

            self.assertEqual(result, 1)
            self.assertTrue(graphs[0].stopped)
            self.assertTrue(graphs[0].waited)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([event["type"] for event in events], ["prepared", "fatal"])
            self.assertEqual(events[-1]["code"], "receiver-audio-timeout")
            self.assertIsNone(events[-1]["firstAudioAt"])

    def test_stop_before_first_audio_is_not_reported_as_healthy_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, _reference = self.make_reference(root, seed=31)
            config = self.make_config(root, reference_path)
            commands = BlockingCommandStream(
                json.dumps(
                    {
                        "v": 1,
                        "command": "stop",
                        "sessionId": config.session_id,
                        "reason": "user",
                    }
                )
                + "\n"
            )

            def graph_factory(
                _station_hz: int,
                _uri: str | None,
                tap: LiveAudioTap,
            ) -> FakeAudioGraph:
                graph = FakeAudioGraph(tap, np.empty(0, dtype=np.float32), time.time())
                original_start = graph.start

                def start_and_stop() -> None:
                    original_start()
                    commands.release.set()

                graph.start = start_and_stop  # type: ignore[method-assign]
                return graph

            output = io.StringIO()
            result = run_agent(
                config,
                event_stream=output,
                command_stream=commands,
                graph_factory=graph_factory,
                audio_timeout_seconds=0.5,
            )

            self.assertEqual(result, 0)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual([event["type"] for event in events], ["prepared", "stopped"])
            self.assertIsNone(events[-1]["firstAudioAt"])
            self.assertEqual(events[-1]["captureHealth"], "not-started")
            manifest = json.loads(
                (config.spool_dir / events[-1]["manifestFile"]).read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["captureHealth"], "not-started")

    def test_matcher_failure_stops_graph_even_with_a_full_queue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, _reference = self.make_reference(root, seed=29)
            config = self.make_config(root, reference_path)
            graphs: list[FakeAudioGraph] = []

            def graph_factory(
                _station_hz: int,
                _uri: str | None,
                tap: LiveAudioTap,
            ) -> FakeAudioGraph:
                # Invalid dtype is rejected immediately while many later
                # chunks remain queued, reproducing a fatal matcher boundary.
                graph = FakeAudioGraph(
                    tap,
                    np.ones(AUDIO_RATE * 128, dtype=np.float64),
                    time.time(),
                )
                graphs.append(graph)
                return graph

            output = io.StringIO()
            result_holder: list[int] = []
            runner = threading.Thread(
                target=lambda: result_holder.append(
                    run_agent(
                        config,
                        event_stream=output,
                        command_stream=None,
                        graph_factory=graph_factory,
                        audio_timeout_seconds=0.1,
                    )
                )
            )
            runner.start()
            runner.join(timeout=2.0)

            self.assertFalse(runner.is_alive())
            self.assertEqual(result_holder, [1])
            self.assertTrue(graphs[0].stopped)
            self.assertTrue(graphs[0].waited)
            events = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(events[-1]["type"], "fatal")
            self.assertEqual(events[-1]["code"], "invalid-audio-item")

    def test_live_matcher_rejects_reference_hash_mismatch_before_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference_path, _reference = self.make_reference(root, seed=23)
            audio_queue: queue.Queue = queue.Queue()
            tap = LiveAudioTap(audio_queue)
            matcher = LiveMatcher(
                session_id=str(uuid.uuid4()),
                reference_path=reference_path,
                expected_reference_sha256="0" * 64,
                audio_queue=audio_queue,
                tap=tap,
                spool_dir=root / "spool",
                station_hz=106_900_000,
                started_at="2026-08-12T00:00:00.000Z",
                software_hashes={},
                emit=lambda _event, _payload: None,
            )

            with self.assertRaisesRegex(ReceiverError, "hash did not match") as caught:
                matcher.prepare_reference()
            self.assertEqual(caught.exception.code, "reference-hash-mismatch")
            self.assertTrue(audio_queue.empty())

    def test_headless_modules_do_not_import_gui_audio_or_transmit_blocks(self) -> None:
        combined = "\n".join(
            (PLUTOFM_ROOT / name).read_text(encoding="utf-8")
            for name in ("receiver_core.py", "receiver_agent.py")
        )
        self.assertNotIn("from PyQt", combined)
        self.assertNotIn("import PyQt", combined)
        self.assertNotIn("from gnuradio import audio", combined)
        self.assertNotIn("fmcomms2_sink", combined)

    def test_cli_contract_defaults_event_fd_and_requires_absolute_paths(self) -> None:
        session_id = str(uuid.uuid4())
        config = parse_args(
            [
                "--protocol",
                "rp-receiver-v1",
                "--session-id",
                session_id,
                "--station-hz",
                "106900000",
                "--reference",
                "/tmp/reference.wav",
                "--reference-sha256",
                "a" * 64,
                "--spool-dir",
                "/tmp/receiver-spool",
            ]
        )
        self.assertEqual(config.event_fd, 3)
        self.assertEqual(config.station_hz, 106_900_000)

        with self.assertRaises(SystemExit):
            parse_args(
                [
                    "--protocol",
                    "rp-receiver-v1",
                    "--session-id",
                    session_id,
                    "--station-hz",
                    "106900000",
                    "--reference",
                    "relative.wav",
                    "--reference-sha256",
                    "a" * 64,
                    "--spool-dir",
                    "/tmp/receiver-spool",
                ]
            )


def _parse_utc(value: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


if __name__ == "__main__":
    unittest.main()
