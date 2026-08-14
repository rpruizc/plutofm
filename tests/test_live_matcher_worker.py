from __future__ import annotations

import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from acoustic_matcher import MATCH_RATE, sha256_file, write_pcm16_wav  # noqa: E402
from plutofm import AUDIO_RATE, LiveAudioTap, LiveMatcherWorker, PlutoFM  # noqa: E402
from test_acoustic_matcher import program_audio  # noqa: E402


class LiveMatcherWorkerTests(unittest.TestCase):
    def test_tap_stop_marker_follows_inflight_audio(self) -> None:
        class GatedQueue(queue.Queue):
            def __init__(self) -> None:
                super().__init__()
                self.audio_entered = threading.Event()
                self.allow_audio = threading.Event()

            def put_nowait(self, item: object) -> None:
                if item is not None:
                    self.audio_entered.set()
                    self.allow_audio.wait(timeout=1.0)
                super().put_nowait(item)

        audio_queue = GatedQueue()
        tap = LiveAudioTap(audio_queue)
        tap.nitems_read = lambda _port: 0  # type: ignore[method-assign]
        tap.set_active(True)
        producer = threading.Thread(
            target=lambda: tap.work([np.ones(480, dtype=np.float32)], [])
        )
        producer.start()
        self.assertTrue(audio_queue.audio_entered.wait(timeout=1.0))

        stop_result: list[bool] = []
        stopper = threading.Thread(
            target=lambda: stop_result.append(tap.deactivate_and_signal_end())
        )
        stopper.start()
        audio_queue.allow_audio.set()
        producer.join(timeout=1.0)
        stopper.join(timeout=1.0)

        first = audio_queue.get_nowait()
        second = audio_queue.get_nowait()
        self.assertIsNotNone(first)
        self.assertIsNone(second)
        self.assertEqual(stop_result, [True])

    def test_tap_full_stop_never_blocks(self) -> None:
        audio_queue: queue.Queue = queue.Queue(maxsize=1)
        audio_queue.put((0, 0.0, np.zeros(1, dtype=np.float32)))
        tap = LiveAudioTap(audio_queue)
        tap.set_active(True)

        started = datetime.now().timestamp()
        self.assertFalse(tap.deactivate_and_signal_end())
        self.assertLess(datetime.now().timestamp() - started, 0.1)

    def test_scans_final_partial_interval_and_emits_one_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            reference_audio = program_audio(9.0, 7)
            reference_path = temporary / "reference.wav"
            write_pcm16_wav(reference_path, reference_audio, sample_rate=MATCH_RATE)
            live = np.concatenate(
                [program_audio(2.0, 1), reference_audio, program_audio(1.0, 2)]
            )
            # The live tap supplies 48 kHz audio. A repeated sample conversion is
            # sufficient here because the source already lives at 8 kHz.
            live_48k = np.repeat(live, AUDIO_RATE // MATCH_RATE).astype(np.float32)
            audio_queue: queue.Queue = queue.Queue(maxsize=512)
            cancellation = threading.Event()
            candidates: list[dict] = []
            failures: list[str] = []
            prepared: list[str] = []
            listening: list[int] = []
            worker = LiveMatcherWorker(
                session_id=1,
                reference_path=reference_path,
                software_hashes={"plutoFmSha256": "p", "matcherSha256": "m"},
                session_id_text="test-session",
                session_manifest_path=temporary / "detections" / "watch_test-session.json",
                audio_queue=audio_queue,
                cancellation=cancellation,
                detections_dir=temporary / "detections",
                station_hz=106_100_000,
                receiver_uri="test",
                receiver_serial="test",
                receiver_firmware="test",
                rf_level_at_start_dbfs=None,
                started_at=datetime.now().astimezone(),
            )
            started_epoch = datetime.now().timestamp()
            chunk = round(0.1 * AUDIO_RATE)

            def begin_live_audio(_session: int, reference_hash: str, _duration: float) -> None:
                prepared.append(reference_hash)
                for first in range(0, live_48k.size, chunk):
                    audio_queue.put(
                        (
                            first,
                            started_epoch + first / AUDIO_RATE,
                            live_48k[first : first + chunk],
                        )
                    )
                audio_queue.put(None)

            worker.prepared.connect(begin_live_audio)
            worker.listening.connect(lambda session, _epoch: listening.append(session))
            worker.matched.connect(lambda _session, payload: candidates.append(payload))
            worker.failed.connect(lambda _session, message: failures.append(message))
            worker.run()

            self.assertEqual(failures, [])
            self.assertEqual(prepared, [sha256_file(reference_path)])
            self.assertEqual(listening, [1])
            self.assertEqual(len(candidates), 1)
            self.assertAlmostEqual(
                datetime.fromisoformat(candidates[0]["observedAt"]).timestamp(),
                started_epoch + 2.0,
                delta=0.1,
            )
            evidence_path = Path(candidates[0]["evidencePath"])
            sidecar_path = Path(candidates[0]["sidecarPath"])
            self.assertTrue(evidence_path.is_file())
            self.assertTrue(sidecar_path.is_file())
            self.assertEqual(candidates[0]["evidenceSha256"], sha256_file(evidence_path))
            self.assertEqual(candidates[0]["watchSessionId"], "test-session")
            self.assertIsNone(candidates[0]["timeUncertaintyMs"])

    def test_fails_if_receiver_audio_never_starts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            reference_path = temporary / "reference.wav"
            write_pcm16_wav(
                reference_path,
                program_audio(9.0, 21),
                sample_rate=MATCH_RATE,
            )
            failures: list[str] = []
            worker = LiveMatcherWorker(
                session_id=2,
                reference_path=reference_path,
                software_hashes={"plutoFmSha256": "p", "matcherSha256": "m"},
                session_id_text="no-audio-session",
                session_manifest_path=temporary / "watch_no-audio-session.json",
                audio_queue=queue.Queue(),
                cancellation=threading.Event(),
                detections_dir=temporary / "detections",
                station_hz=106_100_000,
                receiver_uri="test",
                receiver_serial="test",
                receiver_firmware="test",
                rf_level_at_start_dbfs=None,
                started_at=datetime.now().astimezone(),
                audio_timeout_seconds=0.05,
            )
            worker.failed.connect(lambda _session, message: failures.append(message))

            worker.run()

            self.assertEqual(
                failures,
                ["Receiver audio did not start; listening ended without an absence result."],
            )

    def test_reports_receiver_stall_after_first_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            reference_path = temporary / "reference.wav"
            write_pcm16_wav(
                reference_path,
                program_audio(9.0, 22),
                sample_rate=MATCH_RATE,
            )
            audio_queue: queue.Queue = queue.Queue()
            failures: list[str] = []
            worker = LiveMatcherWorker(
                session_id=4,
                reference_path=reference_path,
                software_hashes={"plutoFmSha256": "p", "matcherSha256": "m"},
                session_id_text="stall-session",
                session_manifest_path=temporary / "watch_stall-session.json",
                audio_queue=audio_queue,
                cancellation=threading.Event(),
                detections_dir=temporary / "detections",
                station_hz=106_100_000,
                receiver_uri="test",
                receiver_serial="test",
                receiver_firmware="test",
                rf_level_at_start_dbfs=None,
                started_at=datetime.now().astimezone(),
                audio_timeout_seconds=0.05,
            )

            def provide_one_chunk(_session: int, _hash: str, _duration: float) -> None:
                audio_queue.put((0, time.time(), np.zeros(480, dtype=np.float32)))

            worker.prepared.connect(provide_one_chunk)
            worker.failed.connect(lambda _session, message: failures.append(message))
            worker.run()

            self.assertEqual(
                failures,
                ["Receiver audio stopped; listening ended without an absence result."],
            )

    def test_persists_a_zero_candidate_session_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest_path = Path(temporary_directory) / "watch_session.json"
            started_at = datetime.now().astimezone()
            fake_radio = SimpleNamespace(
                watch_session_manifest_path=manifest_path,
                watch_started_at=started_at,
                watch_session_uuid="session",
                watch_error=None,
                watch_stop_requested_at=started_at,
                watch_first_audio_at=started_at,
                station_hz=106_100_000,
                uri="test",
                receiver_serial="serial",
                receiver_firmware="firmware",
                watch_reference_path=Path("reference.wav"),
                watch_reference_hash="reference-hash",
                watch_candidate_count=0,
                live_audio_tap=SimpleNamespace(dropped_samples=0),
                watch_software_hashes={"plutoFmSha256": "p", "matcherSha256": "m"},
            )

            PlutoFM._write_watch_manifest(fake_radio)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["state"], "completed")
            self.assertEqual(manifest["completionReason"], "user-stop")
            self.assertEqual(manifest["preliminaryCandidateCount"], 0)
            self.assertEqual(manifest["captureHealth"], "no-tap-gap-observed")
            self.assertFalse(manifest["absenceInferencePermitted"])

    def test_reports_final_scan_persistence_failure_during_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            reference_path = temporary / "reference.wav"
            reference_audio = program_audio(9.0, 31)
            write_pcm16_wav(reference_path, reference_audio, sample_rate=MATCH_RATE)
            live_48k = np.repeat(reference_audio, AUDIO_RATE // MATCH_RATE).astype(np.float32)
            audio_queue: queue.Queue = queue.Queue()
            cancellation = threading.Event()
            failures: list[str] = []
            worker = LiveMatcherWorker(
                session_id=3,
                reference_path=reference_path,
                software_hashes={"plutoFmSha256": "p", "matcherSha256": "m"},
                session_id_text="failed-final-scan",
                session_manifest_path=temporary / "watch_failed-final-scan.json",
                audio_queue=audio_queue,
                cancellation=cancellation,
                detections_dir=temporary / "detections",
                station_hz=106_100_000,
                receiver_uri="test",
                receiver_serial="test",
                receiver_firmware="test",
                rf_level_at_start_dbfs=None,
                started_at=datetime.now().astimezone(),
            )

            def start_then_stop(_session: int, _hash: str, _duration: float) -> None:
                audio_queue.put((0, datetime.now().timestamp(), live_48k))
                cancellation.set()
                audio_queue.put(None)

            def fail_scan(**_kwargs: object) -> tuple[int, int]:
                raise OSError("disk full during final scan")

            worker.prepared.connect(start_then_stop)
            worker.failed.connect(lambda _session, message: failures.append(message))
            worker._scan_window = fail_scan  # type: ignore[method-assign]

            worker.run()

            self.assertEqual(failures, ["disk full during final scan"])


if __name__ == "__main__":
    unittest.main()
