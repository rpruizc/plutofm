#!/usr/bin/env python3
"""PlutoFM: receive-only broadcast FM radio for ADALM-Pluto."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt5 import Qt, sip
from gnuradio import analog, audio, blocks, filter, gr, iio, qtgui
from gnuradio.fft import window
from scipy import signal as scipy_signal

from acoustic_matcher import (
    ALGORITHM_VERSION,
    DEFAULT_THRESHOLD,
    MATCH_RATE,
    MatcherError,
    decode_audio,
    find_matches,
    sha256_file,
    validate_reference,
    write_pcm16_wav,
)


RF_RATE = 1_200_000
RF_DECIMATION = 5
QUAD_RATE = RF_RATE // RF_DECIMATION
AUDIO_DECIMATION = 5
AUDIO_RATE = QUAD_RATE // AUDIO_DECIMATION
DEFAULT_STATION = 106_900_000
DEFAULT_GAIN = 40
FM_MIN_MHZ = 87.5
FM_MAX_MHZ = 107.9
FM_STEP_MHZ = 0.2
MEMORY_SLOT_COUNT = 6
DEFAULT_SCAN_THRESHOLD_DBFS = -38.0
SCAN_SETTLE_MS = 420
WATCH_CHUNK_SECONDS = 5.0
WATCH_QUEUE_CHUNKS = 128
WATCH_EVIDENCE_PADDING_SECONDS = 2.0
WATCH_AUDIO_TIMEOUT_SECONDS = 3.0

COLORS = {
    "void": "#05070a",
    "panel": "#0d121a",
    "panel_alt": "#121a25",
    "line": "#233143",
    "text": "#edf3fb",
    "muted": "#7f8fa6",
    "cyan": "#42ddff",
    "pink": "#ff4081",
    "lime": "#79ffac",
    "amber": "#ffca5c",
}

APP_STYLE = f"""
QWidget {{
    background: {COLORS['void']};
    color: {COLORS['text']};
    font-family: 'Avenir Next';
    font-size: 13px;
}}
QFrame#Header, QFrame#Card, QFrame#PlotFrame {{
    background: {COLORS['panel']};
    border: 1px solid {COLORS['line']};
    border-radius: 12px;
}}
QLabel#Brand {{ font-size: 25px; font-weight: 750; letter-spacing: 3px; }}
QLabel#Eyebrow {{
    color: {COLORS['pink']};
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 2px;
}}
QLabel#Muted {{ color: {COLORS['muted']}; }}
QLabel#Dial {{
    color: {COLORS['cyan']};
    font-family: 'Menlo', monospace;
    font-size: 31px;
    font-weight: 650;
}}
QLabel#BadgeLive {{
    background: #123824;
    border: 1px solid #256f46;
    border-radius: 10px;
    color: {COLORS['lime']};
    font-size: 11px;
    font-weight: 750;
    padding: 5px 10px;
}}
QLabel#BadgeRx {{
    background: #40182a;
    border: 1px solid #743049;
    border-radius: 10px;
    color: #ff91b7;
    font-size: 11px;
    font-weight: 750;
    padding: 5px 10px;
}}
QPushButton {{
    background: {COLORS['panel_alt']};
    border: 1px solid {COLORS['line']};
    border-radius: 7px;
    color: #b8c4d5;
    min-height: 30px;
    padding: 2px 8px;
}}
QPushButton:hover {{ border-color: {COLORS['pink']}; color: #ff91b7; }}
QPushButton:pressed, QPushButton:checked {{ background: #4a1830; border-color: {COLORS['pink']}; color: white; }}
QDoubleSpinBox, QComboBox, QLineEdit {{
    background: {COLORS['panel_alt']};
    border: 1px solid {COLORS['line']};
    border-radius: 7px;
    color: {COLORS['text']};
    min-height: 34px;
    padding: 2px 8px;
}}
QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border-color: {COLORS['cyan']}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QSlider::groove:horizontal {{ background: #182435; border-radius: 3px; height: 6px; }}
QSlider::sub-page:horizontal {{ background: {COLORS['pink']}; border-radius: 3px; }}
QSlider::handle:horizontal {{
    background: white;
    border: 2px solid {COLORS['pink']};
    border-radius: 8px;
    margin: -6px 0;
    width: 16px;
}}
QProgressBar {{
    background: #172230;
    border: 1px solid {COLORS['line']};
    border-radius: 6px;
    height: 11px;
    text-align: center;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {COLORS['pink']}, stop:1 {COLORS['cyan']});
    border-radius: 5px;
}}
"""


STATIONS = [
    ("EXA", 97.3),
    ("GÉNESIS", 98.1),
    ("D99", 98.9),
    ("HERALDO", 99.7),
    ("OPUS", 102.1),
    ("DIGITAL", 102.9),
    ("CLASSIC", 106.9),
]

DEFAULT_MEMORIES = [
    {"label": name, "frequency_mhz": frequency_mhz}
    for name, frequency_mhz in STATIONS[:MEMORY_SLOT_COUNT]
]


def _fresh_default_memories() -> list[dict[str, object] | None]:
    return [dict(memory) for memory in DEFAULT_MEMORIES]


def load_memory_file(path: Path) -> list[dict[str, object] | None]:
    """Load six validated station memories, falling back to local presets."""
    if not path.exists():
        return _fresh_default_memories()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_memories = payload.get("memories", [])
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(
            f"PlutoFM: station memories at {path} were unreadable, using presets: {error}",
            file=sys.stderr,
        )
        return _fresh_default_memories()

    memories: list[dict[str, object] | None] = [None] * MEMORY_SLOT_COUNT
    for index, raw_memory in enumerate(raw_memories[:MEMORY_SLOT_COUNT]):
        if raw_memory is None:
            continue
        try:
            frequency_mhz = round(float(raw_memory["frequency_mhz"]), 1)
            label = str(raw_memory.get("label", "FM")).strip()[:12] or "FM"
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            print(
                f"PlutoFM: memory slot M{index + 1} in {path} was discarded: {error}",
                file=sys.stderr,
            )
            continue
        if FM_MIN_MHZ <= frequency_mhz <= FM_MAX_MHZ:
            memories[index] = {"label": label, "frequency_mhz": frequency_mhz}
        else:
            print(
                f"PlutoFM: memory slot M{index + 1} in {path} was discarded: "
                f"{frequency_mhz:.1f} MHz is outside the FM band.",
                file=sys.stderr,
            )
    return memories


def save_memory_file(path: Path, memories: list[dict[str, object] | None]) -> None:
    """Persist station memories atomically beside the launcher state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    try:
        temporary_path.write_text(
            json.dumps({"version": 1, "memories": memories}, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    except BaseException:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            print(
                f"PlutoFM: incomplete {temporary_path} could not be removed: {cleanup_error}",
                file=sys.stderr,
            )
        raise


def station_label(frequency_mhz: float) -> str:
    for name, known_frequency_mhz in STATIONS:
        if abs(frequency_mhz - known_frequency_mhz) < 0.05:
            return name
    return "FM"


def receiver_metadata(uri: str) -> tuple[str, str]:
    """Read receiver identity without inventing values when IIO metadata is unavailable."""
    try:
        completed = subprocess.run(
            ["iio_info", "-u", uri],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(
            f"PlutoFM: receiver identity is unavailable; iio_info failed: {error}",
            file=sys.stderr,
        )
        return "unavailable", "unavailable"
    serial = "unavailable"
    firmware = "unavailable"
    for line in completed.stdout.splitlines():
        key, separator, value = line.strip().partition(":")
        if not separator:
            continue
        if key == "hw_serial":
            serial = value.strip() or "unavailable"
        elif key == "fw_version":
            firmware = value.strip() or "unavailable"
    return serial, firmware


LiveAudioItem = tuple[int, float, np.ndarray] | None


class LiveAudioTap(gr.sync_block):
    """Non-blocking bounded sink for live demodulated audio."""

    def __init__(self, output_queue: queue.Queue[LiveAudioItem]) -> None:
        gr.sync_block.__init__(
            self,
            name="PlutoFM live matcher tap",
            in_sig=[np.float32],
            out_sig=[],
        )
        self.output_queue = output_queue
        self.active = False
        self.dropped_samples = 0
        self._lock = threading.Lock()

    def set_active(self, active: bool) -> None:
        with self._lock:
            self.active = active

    def deactivate_and_signal_end(self) -> bool:
        """Stop production and place the end marker after every in-flight chunk."""
        with self._lock:
            self.active = False
            try:
                self.output_queue.put_nowait(None)
            except queue.Full:
                return False
        return True

    def reset(self) -> None:
        with self._lock:
            self.dropped_samples = 0
        while True:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break

    def work(self, input_items: list[np.ndarray], output_items: list[np.ndarray]) -> int:
        samples = input_items[0]
        with self._lock:
            if not self.active:
                return len(samples)
            try:
                self.output_queue.put_nowait(
                    (
                        int(self.nitems_read(0)),
                        time.time() - len(samples) / AUDIO_RATE,
                        samples.copy(),
                    )
                )
            except queue.Full:
                self.dropped_samples += len(samples)
        return len(samples)


class LiveMatcherWorker(Qt.QObject):
    prepared = Qt.pyqtSignal(int, str, float)
    listening = Qt.pyqtSignal(int, float)
    progress = Qt.pyqtSignal(int, float, float)
    matched = Qt.pyqtSignal(int, dict)
    failed = Qt.pyqtSignal(int, str)
    finished = Qt.pyqtSignal(int)

    def __init__(
        self,
        *,
        session_id: int,
        reference_path: Path,
        software_hashes: dict[str, str],
        session_id_text: str,
        session_manifest_path: Path,
        audio_queue: queue.Queue[LiveAudioItem],
        cancellation: threading.Event,
        detections_dir: Path,
        station_hz: int,
        receiver_uri: str,
        receiver_serial: str,
        receiver_firmware: str,
        rf_level_at_start_dbfs: float | None,
        started_at: datetime,
        threshold: float = DEFAULT_THRESHOLD,
        audio_timeout_seconds: float = WATCH_AUDIO_TIMEOUT_SECONDS,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.reference_path = reference_path
        self.software_hashes = software_hashes
        self.session_id_text = session_id_text
        self.session_manifest_path = session_manifest_path
        self.audio_queue = audio_queue
        self.cancellation = cancellation
        self.detections_dir = detections_dir
        self.station_hz = station_hz
        self.receiver_uri = receiver_uri
        self.receiver_serial = receiver_serial
        self.receiver_firmware = receiver_firmware
        self.rf_level_at_start_dbfs = rf_level_at_start_dbfs
        self.started_at = started_at
        self.threshold = threshold
        self.audio_timeout_seconds = max(0.01, audio_timeout_seconds)

    @Qt.pyqtSlot()
    def run(self) -> None:
        try:
            reference_hash_before = sha256_file(self.reference_path)
            reference = decode_audio(self.reference_path)
            reference_duration = validate_reference(reference)
            reference_hash = sha256_file(self.reference_path)
            if reference_hash != reference_hash_before:
                raise MatcherError("Reference file changed while it was being prepared.")
            self.prepared.emit(self.session_id, reference_hash, reference_duration)

            live_window = np.empty(0, dtype=np.float32)
            window_start_sample = 0
            window_start_epoch = 0.0
            expected_input_sample: int | None = None
            gap_samples = 0
            last_detection_sample = -10**18
            new_since_scan = 0
            minimum_scan_samples = round(WATCH_CHUNK_SECONDS * AUDIO_RATE)
            maximum_window_samples = round(
                (reference_duration + 2 * WATCH_EVIDENCE_PADDING_SECONDS + WATCH_CHUNK_SECONDS)
                * AUDIO_RATE
            )
            last_audio_monotonic = time.monotonic()
            announced_ready = False

            while True:
                try:
                    item = self.audio_queue.get(timeout=min(0.25, self.audio_timeout_seconds))
                except queue.Empty:
                    if time.monotonic() - last_audio_monotonic > self.audio_timeout_seconds:
                        if announced_ready:
                            raise RuntimeError(
                                "Receiver audio stopped; listening ended without an absence result."
                            )
                        raise RuntimeError(
                            "Receiver audio did not start; listening ended without an absence result."
                        )
                    continue
                if item is None:
                    break
                first_sample, first_sample_epoch, samples = item
                last_audio_monotonic = time.monotonic()
                if not announced_ready:
                    self.listening.emit(self.session_id, first_sample_epoch)
                    announced_ready = True
                if expected_input_sample is None or first_sample != expected_input_sample:
                    if expected_input_sample is not None and first_sample > expected_input_sample:
                        gap_samples += first_sample - expected_input_sample
                    live_window = np.empty(0, dtype=np.float32)
                    window_start_sample = first_sample
                    window_start_epoch = first_sample_epoch
                    new_since_scan = 0
                if live_window.size == 0:
                    window_start_sample = first_sample
                    window_start_epoch = first_sample_epoch
                live_window = np.concatenate((live_window, samples))
                expected_input_sample = first_sample + len(samples)
                new_since_scan += len(samples)
                if live_window.size > maximum_window_samples:
                    trim = live_window.size - maximum_window_samples
                    live_window = live_window[trim:]
                    window_start_sample += trim
                    window_start_epoch += trim / AUDIO_RATE
                if new_since_scan < minimum_scan_samples:
                    continue
                new_since_scan = 0
                last_detection_sample, gap_samples = self._scan_window(
                    live_window=live_window,
                    window_start_sample=window_start_sample,
                    window_start_epoch=window_start_epoch,
                    reference=reference,
                    reference_hash=reference_hash,
                    reference_duration=reference_duration,
                    gap_samples=gap_samples,
                    last_detection_sample=last_detection_sample,
                )
            if announced_ready and new_since_scan:
                self._scan_window(
                    live_window=live_window,
                    window_start_sample=window_start_sample,
                    window_start_epoch=window_start_epoch,
                    reference=reference,
                    reference_hash=reference_hash,
                    reference_duration=reference_duration,
                    gap_samples=gap_samples,
                    last_detection_sample=last_detection_sample,
                )
        except (MatcherError, OSError, RuntimeError, ValueError) as error:
            self.failed.emit(self.session_id, str(error))
        except BaseException as error:
            # An unreported worker exception would surface as a normal stop with
            # zero candidates, which must never be read as an absence result.
            traceback.print_exc()
            self.failed.emit(
                self.session_id,
                f"Listening stopped on an unexpected {type(error).__name__}: {error}",
            )
        finally:
            self.finished.emit(self.session_id)

    def _scan_window(
        self,
        *,
        live_window: np.ndarray,
        window_start_sample: int,
        window_start_epoch: float,
        reference: np.ndarray,
        reference_hash: str,
        reference_duration: float,
        gap_samples: int,
        last_detection_sample: int,
    ) -> tuple[int, int]:
        downsampled = scipy_signal.resample_poly(
            live_window, MATCH_RATE, AUDIO_RATE
        ).astype(np.float32)
        matches = find_matches(
            downsampled,
            reference,
            threshold=self.threshold,
            max_matches=4,
        )
        best_score = max((match.score for match in matches), default=0.0)
        listened_seconds = max(0.0, time.time() - self.started_at.timestamp())
        self.progress.emit(self.session_id, listened_seconds, best_score)
        for match in matches:
            observed_sample = window_start_sample + round(match.offset_seconds * AUDIO_RATE)
            dedupe_samples = round(reference_duration * 0.8 * AUDIO_RATE)
            if observed_sample - last_detection_sample < dedupe_samples:
                continue
            evidence_start = max(
                window_start_sample,
                observed_sample - round(WATCH_EVIDENCE_PADDING_SECONDS * AUDIO_RATE),
            )
            evidence_end = min(
                window_start_sample + live_window.size,
                observed_sample
                + round((reference_duration + WATCH_EVIDENCE_PADDING_SECONDS) * AUDIO_RATE),
            )
            relative_start = evidence_start - window_start_sample
            relative_end = evidence_end - window_start_sample
            evidence = live_window[relative_start:relative_end].copy()
            payload = self._save_detection(
                evidence=evidence,
                reference_hash=reference_hash,
                reference_duration=reference_duration,
                observed_sample=observed_sample,
                evidence_start_sample=evidence_start,
                observed_epoch=window_start_epoch + match.offset_seconds,
                gap_samples=gap_samples,
                match=match,
            )
            last_detection_sample = observed_sample
            self.matched.emit(self.session_id, payload)
        return last_detection_sample, gap_samples

    def _save_detection(
        self,
        *,
        evidence: np.ndarray,
        reference_hash: str,
        reference_duration: float,
        observed_sample: int,
        evidence_start_sample: int,
        observed_epoch: float,
        gap_samples: int,
        match: object,
    ) -> dict[str, object]:
        observed_at = datetime.fromtimestamp(observed_epoch).astimezone()
        identifier = observed_at.strftime("%Y%m%dT%H%M%S_%f%z")
        stem = f"candidate_{self.station_hz / 1_000_000:.1f}MHz_{identifier}"
        evidence_path = (self.detections_dir / f"{stem}.wav").resolve()
        sidecar_path = evidence_path.with_suffix(".json")
        write_pcm16_wav(evidence_path, evidence, sample_rate=AUDIO_RATE)
        payload: dict[str, object] = {
            "state": "preliminary",
            "watchSessionId": self.session_id_text,
            "watchSessionManifestPath": str(self.session_manifest_path),
            "observedAt": observed_at.isoformat(timespec="milliseconds"),
            "stationFrequencyHz": self.station_hz,
            "stationLabel": station_label(self.station_hz / 1_000_000),
            "receiverUri": self.receiver_uri,
            "receiverSerial": self.receiver_serial,
            "receiverFirmware": self.receiver_firmware,
            "watchStartedAt": self.started_at.isoformat(),
            "clockSource": "host-wall-clock-estimate-at-gnuradio-audio-callback",
            "clockOffsetMs": None,
            "timeUncertaintyMs": None,
            "rfLevelAtWatchStartDbfs": (
                round(self.rf_level_at_start_dbfs, 3)
                if self.rf_level_at_start_dbfs is not None
                else None
            ),
            "workerQueueDiscontinuitySamplesBeforeCandidate": gap_samples,
            "algorithm": ALGORITHM_VERSION,
            "threshold": self.threshold,
            "score": round(float(match.score), 6),
            "spectralScore": round(float(match.spectral_score), 6),
            "deltaScore": round(float(match.delta_score), 6),
            "referencePath": str(self.reference_path),
            "referenceSha256": reference_hash,
            "referenceDurationSeconds": round(reference_duration, 6),
            "observedSample": observed_sample,
            "evidenceStartSample": evidence_start_sample,
            "evidencePath": str(evidence_path),
            "evidenceSha256": sha256_file(evidence_path),
            "evidenceDurationSeconds": round(evidence.size / AUDIO_RATE, 6),
            "sampleRate": AUDIO_RATE,
            "sampleClock": "GNU Radio demodulator nitems_read",
            "software": {
                "plutoFmSha256": self.software_hashes["plutoFmSha256"],
                "matcherSha256": self.software_hashes["matcherSha256"],
            },
            "sidecarPath": str(sidecar_path),
        }
        temporary = sidecar_path.with_suffix(".json.tmp")
        try:
            self.detections_dir.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(sidecar_path)
        except BaseException:
            # Evidence without its provenance sidecar is not usable evidence.
            for orphan in (temporary, evidence_path):
                try:
                    orphan.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    print(
                        f"PlutoFM: orphaned {orphan} could not be removed: {cleanup_error}",
                        file=sys.stderr,
                    )
            raise
        return payload


class PlutoFM(gr.top_block, Qt.QWidget):
    """Visual broadcast FM receiver with no transmit blocks."""

    def __init__(
        self,
        station_hz: int,
        uri: str,
        audio_enabled: bool = True,
        scan_threshold_dbfs: float = DEFAULT_SCAN_THRESHOLD_DBFS,
    ) -> None:
        gr.top_block.__init__(self, "PlutoFM")
        Qt.QWidget.__init__(self)
        self.station_hz = station_hz
        self.uri = uri
        self.audio_enabled = audio_enabled
        self.volume_percent = 35
        self.gain = DEFAULT_GAIN
        self.gain_mode = "slow_attack"
        self.scan_threshold_dbfs = scan_threshold_dbfs
        self.last_dbfs = -120.0
        self.rf_level_observed = False
        self.scan_active = False
        self.scan_direction = 0
        self.scan_steps = 0
        self.scan_best_frequency_mhz = self.station_hz / 1_000_000
        self.scan_best_dbfs = -120.0
        self._scan_setting_frequency = False
        self._scan_previous_gain_mode = self.gain_mode
        self._scan_previous_muted = False
        self.state_root = Path(
            os.environ.get("PLUTOFM_STATE_DIR", Path.home() / ".config" / "plutofm")
        ).expanduser().resolve()
        self.memory_path = self.state_root / "memories.json"
        self.recordings_dir = self.state_root / "recordings"
        self.detections_dir = self.state_root / "detections"
        self.memories = load_memory_file(self.memory_path)
        self.recording_sink: blocks.wavfile_sink | None = None
        self.recording_path: Path | None = None
        self.last_recording_path: Path | None = None
        self.live_audio_queue: queue.Queue[LiveAudioItem] = queue.Queue(
            maxsize=WATCH_QUEUE_CHUNKS
        )
        self.live_audio_tap = LiveAudioTap(self.live_audio_queue)
        self.watch_state = "idle"
        self.watch_session_id = 0
        self.watch_reference_path: Path | None = None
        default_reference = Path(__file__).resolve().parent / "4aT.mp3"
        if default_reference.is_file():
            self.watch_reference_path = default_reference
        self.watch_thread: Qt.QThread | None = None
        self.watch_worker: LiveMatcherWorker | None = None
        self.watch_cancellation: threading.Event | None = None
        self.watch_candidate_count = 0
        self.watch_started_at: datetime | None = None
        self.watch_session_uuid: str | None = None
        self.watch_session_manifest_path: Path | None = None
        self.watch_reference_hash: str | None = None
        self.watch_software_hashes: dict[str, str] = {}
        self.watch_first_audio_at: datetime | None = None
        self.watch_stop_requested_at: datetime | None = None
        self.watch_error: str | None = None
        self._close_requested = False
        self.receiver_serial, self.receiver_firmware = receiver_metadata(self.uri)
        self._stopped = False

        self.setWindowTitle("PlutoFM — Live Broadcast Radio")
        self.setMinimumSize(1220, 780)
        self.resize(1480, 930)
        self.setStyleSheet(APP_STYLE)

        self._build_radio()
        self._build_dsp()
        self._build_sinks()
        self._build_layout()
        self._connect_flowgraph()

        self.meter_timer = Qt.QTimer(self)
        self.meter_timer.timeout.connect(self._update_meter)
        self.meter_timer.start(120)

    def _build_radio(self) -> None:
        self.source = iio.fmcomms2_source_fc32(self.uri, [True, True], 0x8000)
        self.source.set_len_tag_key("")
        self.source.set_frequency(self.station_hz)
        self.source.set_samplerate(RF_RATE)
        self.source.set_gain_mode(0, self.gain_mode)
        self.source.set_gain(0, float(self.gain))
        self.source.set_quadrature(True)
        self.source.set_rfdc(True)
        self.source.set_bbdc(True)
        self.source.set_filter_params("Auto", "", 0, 0)

    def _build_dsp(self) -> None:
        taps = filter.firdes.low_pass(
            1.0,
            RF_RATE,
            100_000,
            25_000,
            window.WIN_HAMMING,
        )
        self.channel_filter = filter.fir_filter_ccc(RF_DECIMATION, taps)
        self.demodulator = analog.wfm_rcv(
            quad_rate=QUAD_RATE,
            audio_decimation=AUDIO_DECIMATION,
        )
        # The Pluto RF clock and Mac audio clock are independent. Producing a
        # tiny surplus lets the blocking audio sink absorb their drift without
        # recurring AudioUnit underruns; the pitch change is imperceptible.
        self.clock_margin = filter.pfb.arb_resampler_fff(1.002)
        self.volume = blocks.multiply_const_ff(self.volume_percent / 100.0)
        self.rms = blocks.rms_cf(0.002)
        self.level_probe = blocks.probe_signal_f()
        if self.audio_enabled:
            self.audio_output = audio.sink(AUDIO_RATE, "", True)
        else:
            self.audio_output = blocks.null_sink(gr.sizeof_float)

    def _build_sinks(self) -> None:
        self.rf_spectrum = qtgui.freq_sink_c(
            2048,
            window.WIN_BLACKMAN_hARRIS,
            self.station_hz,
            RF_RATE,
            "",
            1,
        )
        self.rf_spectrum.set_update_time(0.08)
        self.rf_spectrum.set_y_axis(-120, 0)
        self.rf_spectrum.set_y_label("POWER", "dBFS")
        self.rf_spectrum.set_fft_average(0.2)
        self.rf_spectrum.enable_autoscale(False)
        self.rf_spectrum.enable_grid(True)
        self.rf_spectrum.enable_axis_labels(True)
        self.rf_spectrum.enable_control_panel(False)
        self.rf_spectrum.set_line_label(0, "FM BAND")
        self.rf_spectrum.set_line_color(0, COLORS["cyan"])
        self.rf_spectrum.set_line_width(0, 2)

        self.waterfall = qtgui.waterfall_sink_c(
            1024,
            window.WIN_BLACKMAN_hARRIS,
            self.station_hz,
            RF_RATE,
            "",
            1,
        )
        self.waterfall.set_update_time(0.04)
        self.waterfall.set_intensity_range(-110, -25)
        self.waterfall.set_color_map(0, qtgui.INTENSITY_COLOR_MAP_TYPE_SUNSET)
        self.waterfall.enable_axis_labels(True)
        self.waterfall.enable_grid(False)
        self.waterfall.set_line_label(0, "FM BAND")

        self.audio_scope = qtgui.time_sink_f(2048, AUDIO_RATE, "", 1)
        self.audio_scope.set_update_time(0.06)
        self.audio_scope.set_y_axis(-1.0, 1.0)
        self.audio_scope.set_y_label("AUDIO", "")
        self.audio_scope.enable_autoscale(False)
        self.audio_scope.enable_grid(True)
        self.audio_scope.enable_axis_labels(True)
        self.audio_scope.enable_control_panel(False)
        self.audio_scope.set_line_label(0, "DEMODULATED AUDIO")
        self.audio_scope.set_line_color(0, COLORS["pink"])
        self.audio_scope.set_line_width(0, 2)

    def _connect_flowgraph(self) -> None:
        self.connect(self.source, self.rf_spectrum)
        self.connect(self.source, self.waterfall)
        self.connect(self.source, self.channel_filter)
        self.connect(self.channel_filter, self.demodulator)
        self.connect(self.channel_filter, self.rms, self.level_probe)
        self.connect(self.demodulator, self.clock_margin, self.volume)
        self.connect(self.demodulator, self.live_audio_tap)
        self.connect(self.volume, self.audio_output)
        self.connect(self.volume, self.audio_scope)

    def _build_layout(self) -> None:
        root = Qt.QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)
        root.addWidget(self._header())

        body = Qt.QHBoxLayout()
        body.setSpacing(12)
        controls_scroll = Qt.QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(Qt.QFrame.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.Qt.ScrollBarAlwaysOff)
        controls_scroll.setFixedWidth(338)
        controls_scroll.setWidget(self._controls())
        body.addWidget(controls_scroll, 0)
        body.addWidget(self._visuals(), 1)
        root.addLayout(body, 1)

    def _header(self) -> Qt.QFrame:
        frame = Qt.QFrame()
        frame.setObjectName("Header")
        layout = Qt.QHBoxLayout(frame)
        layout.setContentsMargins(18, 12, 16, 12)

        mark = Qt.QLabel("FM")
        mark.setAlignment(Qt.Qt.AlignCenter)
        mark.setFixedSize(48, 48)
        mark.setStyleSheet(
            f"background: {COLORS['pink']}; color: white; border-radius: 24px; "
            "font-size: 16px; font-weight: 900;"
        )
        layout.addWidget(mark)
        names = Qt.QVBoxLayout()
        names.setSpacing(0)
        brand = Qt.QLabel("PLUTO FM")
        brand.setObjectName("Brand")
        subtitle = Qt.QLabel("MONTERREY  /  LIVE SOFTWARE-DEFINED RADIO")
        subtitle.setObjectName("Muted")
        names.addWidget(brand)
        names.addWidget(subtitle)
        layout.addLayout(names)
        layout.addStretch(1)

        self.live_badge = Qt.QLabel("●  ON AIR" if self.audio_enabled else "●  VISUAL TEST")
        self.live_badge.setObjectName("BadgeLive")
        layout.addWidget(self.live_badge)
        rx_badge = Qt.QLabel("RX ONLY")
        rx_badge.setObjectName("BadgeRx")
        layout.addWidget(rx_badge)
        return frame

    def _card(self, title: str) -> tuple[Qt.QFrame, Qt.QVBoxLayout]:
        frame = Qt.QFrame()
        frame.setObjectName("Card")
        layout = Qt.QVBoxLayout(frame)
        layout.setContentsMargins(14, 13, 14, 14)
        layout.setSpacing(9)
        label = Qt.QLabel(title)
        label.setObjectName("Eyebrow")
        layout.addWidget(label)
        return frame, layout

    def _controls(self) -> Qt.QWidget:
        panel = Qt.QWidget()
        panel.setFixedWidth(320)
        stack = Qt.QVBoxLayout(panel)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(10)

        tuner, tuner_layout = self._card("01  STATION")
        self.dial = Qt.QLabel(f"{self.station_hz / 1_000_000:.1f} MHz")
        self.dial.setObjectName("Dial")
        tuner_layout.addWidget(self.dial)
        station_label = Qt.QLabel("FM FREQUENCY")
        station_label.setObjectName("Muted")
        tuner_layout.addWidget(station_label)
        self.station_input = Qt.QDoubleSpinBox()
        self.station_input.setDecimals(1)
        self.station_input.setRange(FM_MIN_MHZ, FM_MAX_MHZ)
        self.station_input.setSingleStep(0.2)
        self.station_input.setValue(self.station_hz / 1_000_000)
        self.station_input.setSuffix(" MHz")
        self.station_input.valueChanged.connect(self._tune_mhz)
        tuner_layout.addWidget(self.station_input)

        seek = Qt.QHBoxLayout()
        down = Qt.QPushButton("◀  0.2 MHz")
        up = Qt.QPushButton("0.2 MHz  ▶")
        down.clicked.connect(lambda: self.station_input.setValue(self.station_input.value() - 0.2))
        up.clicked.connect(lambda: self.station_input.setValue(self.station_input.value() + 0.2))
        seek.addWidget(down)
        seek.addWidget(up)
        tuner_layout.addLayout(seek)

        autoscan = Qt.QHBoxLayout()
        self.scan_backward_button = Qt.QPushButton("◀  AUTOSCAN")
        self.scan_forward_button = Qt.QPushButton("AUTOSCAN  ▶")
        self.scan_backward_button.clicked.connect(lambda: self.start_autoscan(-1))
        self.scan_forward_button.clicked.connect(lambda: self.start_autoscan(1))
        autoscan.addWidget(self.scan_backward_button)
        autoscan.addWidget(self.scan_forward_button)
        tuner_layout.addLayout(autoscan)
        self.scan_status = Qt.QLabel("READY  •  0.2 MHz CHANNELS")
        self.scan_status.setObjectName("Muted")
        self.scan_status.setWordWrap(True)
        tuner_layout.addWidget(self.scan_status)
        stack.addWidget(tuner)

        memories, memory_layout = self._card("03  STATION MEMORIES")
        memory_grid = Qt.QGridLayout()
        memory_grid.setSpacing(6)
        self.memory_buttons: list[Qt.QPushButton] = []
        for index in range(MEMORY_SLOT_COUNT):
            button = Qt.QPushButton()
            button.clicked.connect(lambda _checked=False, slot=index: self._memory_pressed(slot))
            button.setContextMenuPolicy(Qt.Qt.CustomContextMenu)
            button.customContextMenuRequested.connect(
                lambda position, slot=index: self._memory_context_menu(slot, position)
            )
            memory_grid.addWidget(button, index // 2, index % 2)
            self.memory_buttons.append(button)
        memory_layout.addLayout(memory_grid)
        self.store_memory_button = Qt.QPushButton("STORE CURRENT")
        self.store_memory_button.setCheckable(True)
        self.store_memory_button.toggled.connect(self._set_store_mode)
        memory_layout.addWidget(self.store_memory_button)
        self.memory_hint = Qt.QLabel("Click to recall  •  Store then choose  •  Right-click to clear")
        self.memory_hint.setObjectName("Muted")
        self.memory_hint.setWordWrap(True)
        memory_layout.addWidget(self.memory_hint)
        self._refresh_memory_buttons()
        stack.addWidget(memories)

        reception, reception_layout = self._card("04  RECEPTION")
        meter_row = Qt.QHBoxLayout()
        meter_label = Qt.QLabel("SIGNAL")
        meter_label.setObjectName("Muted")
        self.db_label = Qt.QLabel("— dBFS")
        self.db_label.setStyleSheet(f"color: {COLORS['cyan']}; font-family: 'Menlo', monospace;")
        meter_row.addWidget(meter_label)
        meter_row.addStretch(1)
        meter_row.addWidget(self.db_label)
        reception_layout.addLayout(meter_row)
        self.signal_meter = Qt.QProgressBar()
        self.signal_meter.setRange(0, 100)
        self.signal_meter.setValue(0)
        self.signal_meter.setTextVisible(False)
        reception_layout.addWidget(self.signal_meter)

        threshold_row = Qt.QHBoxLayout()
        threshold_label = Qt.QLabel("AUTOSCAN STOP")
        threshold_label.setObjectName("Muted")
        self.scan_threshold_input = Qt.QDoubleSpinBox()
        self.scan_threshold_input.setDecimals(1)
        self.scan_threshold_input.setRange(-60.0, -10.0)
        self.scan_threshold_input.setSingleStep(1.0)
        self.scan_threshold_input.setValue(self.scan_threshold_dbfs)
        self.scan_threshold_input.setSuffix(" dBFS")
        self.scan_threshold_input.valueChanged.connect(self._set_scan_threshold)
        threshold_row.addWidget(threshold_label)
        threshold_row.addStretch(1)
        threshold_row.addWidget(self.scan_threshold_input)
        reception_layout.addLayout(threshold_row)

        gain_label = Qt.QLabel("GAIN CONTROL")
        gain_label.setObjectName("Muted")
        reception_layout.addWidget(gain_label)
        self.gain_mode_combo = Qt.QComboBox()
        self.gain_mode_combo.addItem("Slow AGC", "slow_attack")
        self.gain_mode_combo.addItem("Fast AGC", "fast_attack")
        self.gain_mode_combo.addItem("Manual", "manual")
        self.gain_mode_combo.currentIndexChanged.connect(self._set_gain_mode)
        reception_layout.addWidget(self.gain_mode_combo)
        self.gain_slider = Qt.QSlider(Qt.Qt.Horizontal)
        self.gain_slider.setRange(-3, 71)
        self.gain_slider.setValue(self.gain)
        self.gain_slider.setEnabled(False)
        self.gain_slider.valueChanged.connect(self._set_gain)
        reception_layout.addWidget(self.gain_slider)
        stack.addWidget(reception)

        sound, sound_layout = self._card("05  AUDIO")
        volume_row = Qt.QHBoxLayout()
        volume_label = Qt.QLabel("VOLUME")
        volume_label.setObjectName("Muted")
        self.volume_label = Qt.QLabel(f"{self.volume_percent}%")
        self.volume_label.setStyleSheet(f"color: {COLORS['amber']}; font-family: 'Menlo', monospace;")
        volume_row.addWidget(volume_label)
        volume_row.addStretch(1)
        volume_row.addWidget(self.volume_label)
        sound_layout.addLayout(volume_row)
        self.volume_slider = Qt.QSlider(Qt.Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(self.volume_percent)
        self.volume_slider.valueChanged.connect(self._set_volume)
        sound_layout.addWidget(self.volume_slider)
        self.mute_button = Qt.QPushButton("MUTE")
        self.mute_button.setCheckable(True)
        self.mute_button.toggled.connect(self._set_mute)
        sound_layout.addWidget(self.mute_button)

        recording_buttons = Qt.QHBoxLayout()
        self.start_recording_button = Qt.QPushButton("START RECORDING")
        self.start_recording_button.clicked.connect(self._start_recording)
        self.stop_recording_button = Qt.QPushButton("STOP RECORDING")
        self.stop_recording_button.clicked.connect(self._stop_recording)
        self.stop_recording_button.setEnabled(False)
        recording_buttons.addWidget(self.start_recording_button)
        recording_buttons.addWidget(self.stop_recording_button)
        sound_layout.addLayout(recording_buttons)
        self.recording_path_field = Qt.QLineEdit(str(self.recordings_dir))
        self.recording_path_field.setReadOnly(True)
        self.recording_path_field.setToolTip("Recording folder; click the field to select and copy the path")
        sound_layout.addWidget(self.recording_path_field)
        stack.addWidget(sound)

        watcher, watcher_layout = self._card("02  LIVE MATCH")
        reference_row = Qt.QHBoxLayout()
        self.select_reference_button = Qt.QPushButton("SELECT REFERENCE")
        self.select_reference_button.clicked.connect(self._select_watch_reference)
        reference_row.addWidget(self.select_reference_button)
        watcher_layout.addLayout(reference_row)
        self.watch_reference_field = Qt.QLineEdit(
            str(self.watch_reference_path) if self.watch_reference_path else "No reference selected"
        )
        self.watch_reference_field.setReadOnly(True)
        watcher_layout.addWidget(self.watch_reference_field)
        watch_buttons = Qt.QHBoxLayout()
        self.start_watching_button = Qt.QPushButton("START LISTENING")
        self.start_watching_button.clicked.connect(self._start_watching)
        self.stop_watching_button = Qt.QPushButton("STOP LISTENING")
        self.stop_watching_button.clicked.connect(self._stop_watching)
        self.stop_watching_button.setEnabled(False)
        watch_buttons.addWidget(self.start_watching_button)
        watch_buttons.addWidget(self.stop_watching_button)
        watcher_layout.addLayout(watch_buttons)
        self.watch_status = Qt.QLabel("READY — preliminary bench candidates only")
        self.watch_status.setObjectName("Muted")
        self.watch_status.setWordWrap(True)
        watcher_layout.addWidget(self.watch_status)
        self.watch_evidence_field = Qt.QLineEdit(str(self.detections_dir))
        self.watch_evidence_field.setReadOnly(True)
        self.watch_evidence_field.setToolTip("Candidate evidence folder")
        watcher_layout.addWidget(self.watch_evidence_field)
        stack.insertWidget(1, watcher)

        self.recording_tuning_controls = [
            self.station_input,
            down,
            up,
            self.scan_backward_button,
            self.scan_forward_button,
            self.store_memory_button,
            *self.memory_buttons,
        ]
        self.watch_locked_controls = [
            *self.recording_tuning_controls,
            self.gain_mode_combo,
            self.gain_slider,
            self.scan_threshold_input,
            self.start_recording_button,
        ]

        safety, safety_layout = self._card("SAFE MODE")
        note = Qt.QLabel("Receive and demodulate only. This flowgraph contains no transmitter.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        safety_layout.addWidget(note)
        stack.addWidget(safety)
        stack.addStretch(1)
        return panel

    def _visuals(self) -> Qt.QWidget:
        panel = Qt.QWidget()
        stack = Qt.QVBoxLayout(panel)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(10)
        spectrum_widget = sip.wrapinstance(self.rf_spectrum.qwidget(), Qt.QWidget)
        waterfall_widget = sip.wrapinstance(self.waterfall.qwidget(), Qt.QWidget)
        audio_widget = sip.wrapinstance(self.audio_scope.qwidget(), Qt.QWidget)
        stack.addWidget(self._plot_frame("FM BAND SPECTRUM", "1.2 MHz LIVE SPAN", spectrum_widget), 5)
        lower = Qt.QHBoxLayout()
        lower.setSpacing(10)
        lower.addWidget(self._plot_frame("WATERFALL", "SIGNAL HISTORY", waterfall_widget), 3)
        lower.addWidget(self._plot_frame("AUDIO SCOPE", "48 kHz DEMODULATED", audio_widget), 2)
        stack.addLayout(lower, 5)
        return panel

    def _plot_frame(self, title: str, detail: str, widget: Qt.QWidget) -> Qt.QFrame:
        frame = Qt.QFrame()
        frame.setObjectName("PlotFrame")
        layout = Qt.QVBoxLayout(frame)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        heading = Qt.QHBoxLayout()
        title_label = Qt.QLabel(title)
        title_label.setObjectName("Eyebrow")
        detail_label = Qt.QLabel(detail)
        detail_label.setObjectName("Muted")
        heading.addWidget(title_label)
        heading.addStretch(1)
        heading.addWidget(detail_label)
        layout.addLayout(heading)
        layout.addWidget(widget, 1)
        return frame

    def _tune_mhz(self, mhz: float) -> None:
        if self.scan_active and not self._scan_setting_frequency:
            self._finish_scan("SCAN CANCELLED", found=False, tune_best=False)
        self.station_hz = int(round(mhz * 1_000_000))
        self.source.set_frequency(self.station_hz)
        self.rf_spectrum.set_frequency_range(self.station_hz, RF_RATE)
        self.waterfall.set_frequency_range(self.station_hz, RF_RATE)
        self.dial.setText(f"{mhz:.1f} MHz")

    def _current_dbfs(self) -> float:
        level = max(float(self.level_probe.level()), 1e-9)
        return 20.0 * math.log10(level)

    def _set_scan_threshold(self, value: float) -> None:
        self.scan_threshold_dbfs = float(value)

    def start_autoscan(self, direction: int) -> None:
        """Scan one FM raster channel at a time until the signal crosses the threshold."""
        direction = 1 if direction >= 0 else -1
        if self.scan_active:
            self._finish_scan("SCAN STOPPED", found=False, tune_best=False)
            return

        self.scan_active = True
        self.scan_direction = direction
        self.scan_steps = 0
        self.scan_best_frequency_mhz = self.station_hz / 1_000_000
        self.scan_best_dbfs = -120.0
        self._scan_previous_gain_mode = self.gain_mode
        self._scan_previous_muted = self.mute_button.isChecked()
        self.source.set_gain_mode(0, "fast_attack")
        self.volume.set_k(0.0)
        self.volume_slider.setEnabled(False)
        self.mute_button.setEnabled(False)
        self.gain_mode_combo.setEnabled(False)
        self.gain_slider.setEnabled(False)
        self.scan_threshold_input.setEnabled(False)
        self.store_memory_button.setEnabled(False)
        self.scan_backward_button.setText("STOP" if direction < 0 else "◀  AUTOSCAN")
        self.scan_forward_button.setText("STOP" if direction > 0 else "AUTOSCAN  ▶")
        self.scan_status.setStyleSheet(f"color: {COLORS['amber']};")
        arrow = "▶" if direction > 0 else "◀"
        self.scan_status.setText(f"SCANNING {arrow}  •  STOP ≥ {self.scan_threshold_dbfs:.1f} dBFS")
        self._scan_next()

    def _scan_next(self) -> None:
        if not self.scan_active:
            return
        current_mhz = self.station_hz / 1_000_000
        next_mhz = round(current_mhz + self.scan_direction * FM_STEP_MHZ, 1)
        if next_mhz > FM_MAX_MHZ:
            next_mhz = FM_MIN_MHZ
        elif next_mhz < FM_MIN_MHZ:
            next_mhz = FM_MAX_MHZ

        self._scan_setting_frequency = True
        self.station_input.setValue(next_mhz)
        self._scan_setting_frequency = False
        Qt.QTimer.singleShot(SCAN_SETTLE_MS, self._evaluate_scan)

    def _evaluate_scan(self) -> None:
        if not self.scan_active:
            return
        dbfs = self._current_dbfs()
        frequency_mhz = self.station_hz / 1_000_000
        self.scan_steps += 1
        if dbfs > self.scan_best_dbfs:
            self.scan_best_dbfs = dbfs
            self.scan_best_frequency_mhz = frequency_mhz

        if dbfs >= self.scan_threshold_dbfs:
            self._finish_scan(
                f"LOCKED  {frequency_mhz:.1f} MHz  •  {dbfs:.1f} dBFS",
                found=True,
                tune_best=False,
            )
            return

        channel_count = int(round((FM_MAX_MHZ - FM_MIN_MHZ) / FM_STEP_MHZ)) + 1
        if self.scan_steps >= channel_count:
            self._finish_scan(
                f"NO MATCH  •  BEST {self.scan_best_frequency_mhz:.1f} MHz  {self.scan_best_dbfs:.1f} dBFS",
                found=False,
                tune_best=True,
            )
            return
        self._scan_next()

    def _finish_scan(self, message: str, *, found: bool, tune_best: bool) -> None:
        if tune_best:
            self._scan_setting_frequency = True
            self.station_input.setValue(self.scan_best_frequency_mhz)
            self._scan_setting_frequency = False

        self.scan_active = False
        self.source.set_gain_mode(0, self._scan_previous_gain_mode)
        if self._scan_previous_gain_mode == "manual":
            self.source.set_gain(0, float(self.gain))
        self.volume.set_k(0.0 if self._scan_previous_muted else self.volume_percent / 100.0)
        self.volume_slider.setEnabled(True)
        self.mute_button.setEnabled(True)
        self.gain_mode_combo.setEnabled(True)
        self.gain_slider.setEnabled(self.gain_mode == "manual")
        self.scan_threshold_input.setEnabled(True)
        self.store_memory_button.setEnabled(True)
        self.scan_backward_button.setText("◀  AUTOSCAN")
        self.scan_forward_button.setText("AUTOSCAN  ▶")
        self.scan_status.setStyleSheet(f"color: {COLORS['lime'] if found else COLORS['muted']};")
        self.scan_status.setText(message)
        print(f"autoscan={message}")

    def _refresh_memory_buttons(self) -> None:
        for index, button in enumerate(self.memory_buttons):
            memory = self.memories[index]
            if memory is None:
                button.setText(f"M{index + 1}  —")
                button.setToolTip("Empty memory slot")
                continue
            frequency_mhz = float(memory["frequency_mhz"])
            label = str(memory["label"])
            button.setText(f"M{index + 1}  {label} · {frequency_mhz:.1f}")
            button.setToolTip(f"Recall {label} at {frequency_mhz:.1f} MHz")

    def _set_store_mode(self, storing: bool) -> None:
        self.store_memory_button.setText("CHOOSE M1–M6" if storing else "STORE CURRENT")
        self.memory_hint.setStyleSheet(f"color: {COLORS['amber'] if storing else COLORS['muted']};")
        self.memory_hint.setText(
            "Choose the memory slot to overwrite"
            if storing
            else "Click to recall  •  Store then choose  •  Right-click to clear"
        )

    def _memory_pressed(self, slot: int) -> None:
        if self.store_memory_button.isChecked():
            frequency_mhz = round(self.station_hz / 1_000_000, 1)
            self.memories[slot] = {
                "label": station_label(frequency_mhz),
                "frequency_mhz": frequency_mhz,
            }
            try:
                save_memory_file(self.memory_path, self.memories)
            except OSError as error:
                self.memory_hint.setText(f"Could not save memories: {error}")
                return
            self._refresh_memory_buttons()
            self.store_memory_button.setChecked(False)
            self.memory_hint.setText(f"Saved {frequency_mhz:.1f} MHz to M{slot + 1}")
            return

        memory = self.memories[slot]
        if memory is None:
            self.memory_hint.setText(f"M{slot + 1} is empty — use Store Current first")
            return
        self.station_input.setValue(float(memory["frequency_mhz"]))
        self.memory_hint.setText(
            f"Recalled M{slot + 1}  •  {memory['label']}  {float(memory['frequency_mhz']):.1f} MHz"
        )

    def _memory_context_menu(self, slot: int, position: Qt.QPoint) -> None:
        button = self.memory_buttons[slot]
        menu = Qt.QMenu(button)
        clear_action = menu.addAction(f"Clear M{slot + 1}")
        if menu.exec_(button.mapToGlobal(position)) != clear_action:
            return
        self.memories[slot] = None
        try:
            save_memory_file(self.memory_path, self.memories)
        except OSError as error:
            self.memory_hint.setText(f"Could not save memories: {error}")
            return
        self._refresh_memory_buttons()
        self.memory_hint.setText(f"Cleared M{slot + 1}")

    def _set_gain_mode(self, index: int) -> None:
        mode = self.gain_mode_combo.itemData(index)
        if not mode:
            return
        self.gain_mode = str(mode)
        self.source.set_gain_mode(0, self.gain_mode)
        self.gain_slider.setEnabled(self.gain_mode == "manual")
        if self.gain_mode == "manual":
            self.source.set_gain(0, float(self.gain))

    def _set_gain(self, gain: int) -> None:
        self.gain = gain
        if self.gain_mode == "manual":
            self.source.set_gain(0, float(gain))

    def _set_volume(self, value: int) -> None:
        self.volume_percent = value
        self.volume_label.setText(f"{value}%")
        if not self.mute_button.isChecked():
            self.volume.set_k(value / 100.0)

    def _set_mute(self, muted: bool) -> None:
        self.volume.set_k(0.0 if muted else self.volume_percent / 100.0)
        self.mute_button.setText("UNMUTE" if muted else "MUTE")

    def _select_watch_reference(self) -> None:
        if self.watch_state != "idle":
            return
        initial = (
            str(self.watch_reference_path.parent)
            if self.watch_reference_path
            else str(Path(__file__).resolve().parent)
        )
        selected, _selected_filter = Qt.QFileDialog.getOpenFileName(
            self,
            "Select known creative",
            initial,
            "Audio (*.wav *.mp3 *.flac *.m4a)",
        )
        if not selected:
            return
        self.watch_reference_path = Path(selected).expanduser().resolve()
        self.watch_reference_field.setText(str(self.watch_reference_path))
        self.watch_reference_field.setToolTip(str(self.watch_reference_path))
        self.watch_status.setStyleSheet(f"color: {COLORS['muted']};")
        self.watch_status.setText("REFERENCE SELECTED — ready to listen")

    def _set_watch_ui(self, state: str) -> None:
        self.watch_state = state
        busy = state != "idle"
        self.select_reference_button.setEnabled(not busy)
        self.start_watching_button.setEnabled(not busy)
        self.stop_watching_button.setEnabled(state in {"preparing", "watching"})
        for control in self.watch_locked_controls:
            control.setEnabled(not busy)
        if not busy:
            self.gain_slider.setEnabled(self.gain_mode == "manual")
            self.start_recording_button.setEnabled(self.recording_sink is None)

    def _start_watching(self) -> None:
        if self.watch_state != "idle":
            return
        if self.recording_sink is not None:
            Qt.QMessageBox.information(
                self,
                "PlutoFM — stop recording",
                "Stop the manual recording before starting automatic listening.",
            )
            return
        if self.scan_active:
            Qt.QMessageBox.information(
                self,
                "PlutoFM — stop autoscan",
                "Stop autoscan and remain tuned to one station before listening.",
            )
            return
        reference_path = self.watch_reference_path
        if reference_path is None or not reference_path.is_file():
            Qt.QMessageBox.information(
                self,
                "PlutoFM — reference required",
                "Select the known creative audio file first.",
            )
            return

        self.watch_session_id += 1
        session_id = self.watch_session_id
        self.watch_candidate_count = 0
        self.watch_started_at = datetime.now().astimezone()
        self.watch_session_uuid = str(uuid.uuid4())
        self.watch_session_manifest_path = (
            self.detections_dir / f"watch_{self.watch_session_uuid}.json"
        ).resolve()
        self.watch_reference_hash = None
        self.watch_software_hashes = {}
        self.watch_first_audio_at = None
        self.watch_stop_requested_at = None
        self.watch_error = None
        self.live_audio_tap.set_active(False)
        self.live_audio_tap.reset()
        cancellation = threading.Event()
        try:
            software_hashes = {
                "plutoFmSha256": sha256_file(Path(__file__).resolve()),
                "matcherSha256": sha256_file(
                    Path(__file__).resolve().with_name("acoustic_matcher.py")
                ),
            }
        except OSError as error:
            Qt.QMessageBox.critical(self, "PlutoFM — code provenance failed", str(error))
            return
        self.watch_software_hashes = software_hashes.copy()
        thread = Qt.QThread(self)
        worker = LiveMatcherWorker(
            session_id=session_id,
            reference_path=reference_path,
            software_hashes=software_hashes,
            session_id_text=self.watch_session_uuid,
            session_manifest_path=self.watch_session_manifest_path,
            audio_queue=self.live_audio_queue,
            cancellation=cancellation,
            detections_dir=self.detections_dir,
            station_hz=self.station_hz,
            receiver_uri=self.uri,
            receiver_serial=self.receiver_serial,
            receiver_firmware=self.receiver_firmware,
            rf_level_at_start_dbfs=self.last_dbfs if self.rf_level_observed else None,
            started_at=self.watch_started_at,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.prepared.connect(self._watch_prepared)
        worker.listening.connect(self._watch_listening)
        worker.progress.connect(self._watch_progress)
        worker.matched.connect(self._watch_matched)
        worker.failed.connect(self._watch_failed)
        worker.finished.connect(self._watch_finished)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(
            lambda active_session=session_id: self._watch_thread_finished(active_session)
        )
        thread.finished.connect(thread.deleteLater)
        self.watch_cancellation = cancellation
        self.watch_thread = thread
        self.watch_worker = worker
        self._set_watch_ui("preparing")
        self.watch_status.setStyleSheet(f"color: {COLORS['amber']};")
        self.watch_status.setText("PREPARING REFERENCE…")
        thread.start()

    @Qt.pyqtSlot(int, str, float)
    def _watch_prepared(self, session_id: int, reference_hash: str, duration: float) -> None:
        if session_id != self.watch_session_id or self.watch_state != "preparing":
            return
        self.live_audio_tap.reset()
        self.live_audio_tap.set_active(True)
        self.watch_reference_hash = reference_hash
        self.watch_status.setStyleSheet(f"color: {COLORS['amber']};")
        self.watch_status.setText(
            f"REFERENCE READY • waiting for receiver audio • {duration:.2f}s • "
            f"{reference_hash[:12]}…"
        )

    @Qt.pyqtSlot(int, float)
    def _watch_listening(self, session_id: int, first_sample_epoch: float) -> None:
        if session_id != self.watch_session_id or self.watch_state != "preparing":
            return
        self.watch_first_audio_at = datetime.fromtimestamp(first_sample_epoch).astimezone()
        self._set_watch_ui("watching")
        self.watch_status.setStyleSheet(f"color: {COLORS['lime']};")
        self.watch_status.setText(
            f"● LISTENING {self.station_hz / 1_000_000:.1f} MHz • live audio received"
        )
        print(
            f"watch_started={self.station_hz / 1_000_000:.1f}MHz "
            f"reference={self.watch_reference_hash}"
        )

    @Qt.pyqtSlot(int, float, float)
    def _watch_progress(self, session_id: int, listened_seconds: float, best_score: float) -> None:
        if session_id != self.watch_session_id or self.watch_state != "watching":
            return
        minutes, seconds = divmod(int(listened_seconds), 60)
        gap_note = ""
        if self.live_audio_tap.dropped_samples:
            gap_note = f" • GAP {self.live_audio_tap.dropped_samples / AUDIO_RATE:.1f}s"
        self.watch_status.setStyleSheet(
            f"color: {COLORS['amber'] if gap_note else COLORS['lime']};"
        )
        self.watch_status.setText(
            f"● LISTENING {minutes:02d}:{seconds:02d} • best {best_score:.3f} / "
            f"{DEFAULT_THRESHOLD:.2f}{gap_note}"
        )

    @Qt.pyqtSlot(int, dict)
    def _watch_matched(self, session_id: int, payload: dict) -> None:
        if session_id != self.watch_session_id or self.watch_state not in {"watching", "stopping"}:
            return
        self.watch_candidate_count += 1
        evidence_path = str(payload["evidencePath"])
        self.watch_evidence_field.setText(evidence_path)
        self.watch_evidence_field.setToolTip(evidence_path)
        self.watch_status.setStyleSheet(f"color: {COLORS['pink']};")
        self.watch_status.setText(
            f"CANDIDATE {self.watch_candidate_count} • score {float(payload['score']):.3f} • "
            f"{payload['observedAt']}"
        )
        Qt.QApplication.beep()
        Qt.QApplication.alert(self, 10_000)
        print(
            f"watch_candidate={payload['observedAt']} score={payload['score']} "
            f"evidence={evidence_path}"
        )

    @Qt.pyqtSlot(int, str)
    def _watch_failed(self, session_id: int, message: str) -> None:
        if session_id != self.watch_session_id:
            return
        self.watch_error = message
        self.live_audio_tap.set_active(False)
        self.watch_status.setStyleSheet(f"color: {COLORS['pink']};")
        self.watch_status.setText(f"LISTENING FAILED — {message}")
        Qt.QMessageBox.critical(self, "PlutoFM — live match failed", message)

    @Qt.pyqtSlot(int)
    def _watch_finished(self, session_id: int) -> None:
        if session_id != self.watch_session_id:
            return
        self.live_audio_tap.set_active(False)
        was_stopping = self.watch_state == "stopping"
        self._set_watch_ui("finalizing")
        if was_stopping:
            gap_seconds = self.live_audio_tap.dropped_samples / AUDIO_RATE
            gap_note = f" • capture gap {gap_seconds:.1f}s" if gap_seconds else ""
            self.watch_status.setStyleSheet(
                f"color: {COLORS['amber'] if gap_seconds else COLORS['muted']};"
            )
            candidate_word = "candidate" if self.watch_candidate_count == 1 else "candidates"
            self.watch_status.setText(
                f"STOPPED • {self.watch_candidate_count} preliminary {candidate_word}{gap_note}"
            )

    def _watch_thread_finished(self, session_id: int) -> None:
        if session_id != self.watch_session_id:
            return
        self.watch_worker = None
        self.watch_thread = None
        self.watch_cancellation = None
        self._write_watch_manifest()
        self._set_watch_ui("idle")
        if self._close_requested:
            Qt.QTimer.singleShot(0, self.close)

    def _write_watch_manifest(self) -> None:
        manifest_path = self.watch_session_manifest_path
        if manifest_path is None or self.watch_started_at is None:
            return
        payload = {
            "sessionId": self.watch_session_uuid,
            "state": "failed" if self.watch_error else "completed",
            "completionReason": (
                "error"
                if self.watch_error
                else "user-stop"
                if self.watch_stop_requested_at
                else "worker-ended"
            ),
            "error": self.watch_error,
            "startedAt": self.watch_started_at.isoformat(),
            "firstAudioAt": (
                self.watch_first_audio_at.isoformat()
                if self.watch_first_audio_at is not None
                else None
            ),
            "stopRequestedAt": (
                self.watch_stop_requested_at.isoformat()
                if self.watch_stop_requested_at is not None
                else None
            ),
            "stoppedAt": datetime.now().astimezone().isoformat(),
            "stationFrequencyHz": self.station_hz,
            "stationLabel": station_label(self.station_hz / 1_000_000),
            "receiverUri": self.uri,
            "receiverSerial": self.receiver_serial,
            "receiverFirmware": self.receiver_firmware,
            "referencePath": str(self.watch_reference_path) if self.watch_reference_path else None,
            "referenceSha256": self.watch_reference_hash,
            "algorithm": ALGORITHM_VERSION,
            "threshold": DEFAULT_THRESHOLD,
            "preliminaryCandidateCount": self.watch_candidate_count,
            "tapDroppedSamples": self.live_audio_tap.dropped_samples,
            "captureHealth": (
                "failed"
                if self.watch_error
                else "gap-observed"
                if self.live_audio_tap.dropped_samples
                else "no-tap-gap-observed"
            ),
            "continuousRawCapturePreserved": False,
            "absenceInferencePermitted": False,
            "software": self.watch_software_hashes,
            "timeBasis": {
                "source": "host wall clock sampled at GNU Radio audio callback",
                "uncertaintyMs": None,
                "synchronizationOffsetMs": None,
            },
            "limitations": [
                "No receiver-synchronized clock offset or uncertainty was measured.",
                "RF, device, and upstream SDR drop continuity are not independently instrumented.",
                "Only bounded candidate evidence is retained; this session cannot prove non-airing.",
            ],
        }
        temporary = manifest_path.with_suffix(".json.tmp")
        try:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(manifest_path)
        except OSError as error:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(
                    f"PlutoFM: incomplete {temporary} could not be removed: {cleanup_error}",
                    file=sys.stderr,
                )
            message = f"The listening session log could not be saved: {error}"
            self.watch_status.setStyleSheet(f"color: {COLORS['pink']};")
            self.watch_status.setText(f"SESSION LOG FAILED — {error}")
            print(f"PlutoFM: {message}", file=sys.stderr)
            Qt.QMessageBox.critical(self, "PlutoFM — session log failed", message)

    def _stop_watching(self, _checked: bool = False) -> None:
        if self.watch_state in {"idle", "stopping", "finalizing"}:
            return
        self.watch_stop_requested_at = datetime.now().astimezone()
        self._set_watch_ui("stopping")
        self.watch_status.setStyleSheet(f"color: {COLORS['amber']};")
        self.watch_status.setText("STOPPING LISTENER…")
        if self.watch_cancellation is not None:
            self.watch_cancellation.set()
        if not self.live_audio_tap.deactivate_and_signal_end():
            self.watch_error = "Listener queue was full while stopping; the final audio boundary is unknown."
        if self.watch_thread is not None:
            self.watch_thread.requestInterruption()
            self.watch_thread.quit()

    def _new_recording_path(self) -> Path:
        captured_at = datetime.now().astimezone()
        timestamp = captured_at.strftime("%Y%m%dT%H%M%S_%f%z")
        frequency_mhz = self.station_hz / 1_000_000
        return self.recordings_dir / f"PlutoFM_{frequency_mhz:.1f}MHz_{timestamp}.wav"

    def _set_recording_ui(self, recording: bool) -> None:
        self.start_recording_button.setEnabled(not recording)
        self.stop_recording_button.setEnabled(recording)
        for control in self.recording_tuning_controls:
            control.setEnabled(not recording)

    def _start_recording(self) -> None:
        if self.recording_sink is not None:
            return
        if self.watch_state != "idle":
            return
        if self.scan_active:
            Qt.QMessageBox.information(
                self,
                "PlutoFM — stop autoscan",
                "Stop autoscan and remain tuned to one station before recording.",
            )
            return

        destination = self._new_recording_path().resolve()
        sink: blocks.wavfile_sink | None = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            sink = blocks.wavfile_sink(
                str(destination),
                1,
                AUDIO_RATE,
                blocks.FORMAT_WAV,
                blocks.FORMAT_PCM_16,
                False,
            )
            self.lock()
            try:
                self.connect(self.demodulator, sink)
            finally:
                self.unlock()
        except (OSError, RuntimeError) as error:
            details = [str(error)]
            if sink is not None:
                try:
                    sink.stop()
                except RuntimeError as stop_error:
                    details.append(f"The partial sink could not be stopped: {stop_error}")
            try:
                destination.unlink(missing_ok=True)
            except OSError as cleanup_error:
                details.append(f"{destination} could not be removed: {cleanup_error}")
            message = "\n\n".join(details)
            print(f"PlutoFM: recording could not be started: {message}", file=sys.stderr)
            Qt.QMessageBox.critical(
                self,
                "PlutoFM — recording failed",
                f"The recording could not be started.\n\n{message}",
            )
            return

        self.recording_sink = sink
        self.recording_path = destination
        self.recording_path_field.setText(str(destination))
        self.recording_path_field.setToolTip(f"Recording now: {destination}")
        self._set_recording_ui(True)
        print(f"recording_started={destination}")

    def _stop_recording(self, _checked: bool = False, *, show_dialog: bool = True) -> Path | None:
        sink = self.recording_sink
        destination = self.recording_path
        if sink is None or destination is None:
            return None

        try:
            self.lock()
            try:
                self.disconnect(self.demodulator, sink)
            finally:
                self.unlock()
            sink.stop()
        except (OSError, RuntimeError) as error:
            self.recording_sink = None
            self.recording_path = None
            self._set_recording_ui(False)
            Qt.QMessageBox.critical(
                self,
                "PlutoFM — recording error",
                f"The WAV file could not be finalized.\n\n{error}\n\n{destination}",
            )
            return None

        invalid_reason: str | None = None
        try:
            with wave.open(str(destination), "rb") as wav_file:
                channels = wav_file.getnchannels()
                frame_rate = wav_file.getframerate()
                sample_width = wav_file.getsampwidth()
                frames = wav_file.getnframes()
            if (channels, frame_rate, sample_width) != (1, AUDIO_RATE, 2) or frames <= 0:
                invalid_reason = (
                    f"Expected mono 16-bit {AUDIO_RATE} Hz audio with at least one frame, "
                    f"found {channels} channel(s), {sample_width * 8}-bit, "
                    f"{frame_rate} Hz, {frames} frame(s)."
                )
        except (OSError, EOFError, wave.Error) as error:
            invalid_reason = f"The WAV header could not be read: {error}"

        if invalid_reason is not None:
            self.recording_sink = None
            self.recording_path = None
            self._set_recording_ui(False)
            print(
                f"PlutoFM: recording {destination} is unusable: {invalid_reason}",
                file=sys.stderr,
            )
            Qt.QMessageBox.critical(
                self,
                "PlutoFM — recording invalid",
                "The WAV file did not finalize correctly and should not be used.\n\n"
                f"{invalid_reason}\n\n{destination}",
            )
            return None

        self.recording_sink = None
        self.recording_path = None
        self.last_recording_path = destination
        self._set_recording_ui(False)
        self.recording_path_field.setText(str(destination))
        self.recording_path_field.setToolTip(f"Saved WAV file: {destination}")
        print(f"recording_saved={destination}")
        if show_dialog:
            Qt.QMessageBox.information(
                self,
                "PlutoFM — recording saved",
                f"Your WAV file is ready for Audacity:\n\n{destination}",
            )
        return destination

    def _update_meter(self) -> None:
        self.last_dbfs = self._current_dbfs()
        self.rf_level_observed = True
        self.db_label.setText(f"{self.last_dbfs:5.1f} dBFS")
        meter_value = int(max(0.0, min(100.0, (self.last_dbfs + 100.0) * 1.25)))
        self.signal_meter.setValue(meter_value)

    def stop_flowgraph(self) -> bool:
        if self._stopped:
            return True
        if self.watch_state != "idle":
            self._close_requested = True
            self._stop_watching()
            return False
        if self.recording_sink is not None:
            self._stop_recording(show_dialog=False)
        self._stopped = True
        self.scan_active = False
        self.meter_timer.stop()
        self.stop()
        self.wait()
        return True

    def closeEvent(self, event: Qt.QCloseEvent) -> None:  # noqa: N802 - Qt API
        if self.stop_flowgraph():
            event.accept()
            application = Qt.QApplication.instance()
            if application is not None:
                Qt.QTimer.singleShot(0, application.quit)
        else:
            event.ignore()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Receive-only PlutoSDR broadcast FM radio")
    parser.add_argument("--station", type=float, default=DEFAULT_STATION / 1_000_000, help="FM station in MHz")
    parser.add_argument("--uri", help="IIO context URI; default is automatic Pluto discovery")
    parser.add_argument(
        "--scan-threshold",
        type=float,
        default=DEFAULT_SCAN_THRESHOLD_DBFS,
        help="Autoscan stop threshold in dBFS",
    )
    parser.add_argument(
        "--autoscan",
        choices=("forward", "backward"),
        help="Begin autoscan shortly after launch",
    )
    parser.add_argument("--no-audio", action="store_true", help="Use a null audio sink for visual testing")
    parser.add_argument("--screenshot", type=Path, help="Capture the live window to this PNG")
    parser.add_argument("--quit-after", type=float, help="Exit automatically after this many seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Qt.QApplication.setAttribute(Qt.Qt.AA_EnableHighDpiScaling, True)
    Qt.QApplication.setAttribute(Qt.Qt.AA_UseHighDpiPixmaps, True)
    app = Qt.QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("PlutoFM")
    app.setStyle("Fusion")

    try:
        uri = args.uri or iio.get_pluto_uri()
    except RuntimeError as error:
        message = (
            "No ADALM-Pluto was found. Reconnect its USB cable, wait for the "
            "PlutoSDR volume or Ethernet interface to appear, then launch PlutoFM again."
        )
        print(f"PlutoFM: {message}\nPlutoFM: discovery reported: {error}", file=sys.stderr)
        Qt.QMessageBox.critical(None, "PlutoFM — device not found", message)
        return 2

    try:
        radio = PlutoFM(
            int(round(args.station * 1_000_000)),
            uri=uri,
            audio_enabled=not args.no_audio,
            scan_threshold_dbfs=args.scan_threshold,
        )
    except RuntimeError as error:
        message = f"The PlutoSDR was discovered at {uri}, but its IIO context could not be opened.\n\n{error}"
        print(f"PlutoFM: {message}", file=sys.stderr)
        Qt.QMessageBox.critical(None, "PlutoFM — connection failed", message)
        return 2
    radio.show()
    radio.start()
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    if args.autoscan:
        direction = 1 if args.autoscan == "forward" else -1
        Qt.QTimer.singleShot(900, lambda: radio.start_autoscan(direction))

    if args.screenshot:
        destination = args.screenshot.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)

        def capture() -> None:
            app.processEvents()
            if radio.grab().save(str(destination), "PNG"):
                print(f"screenshot={destination}")
            else:
                print(f"Failed to save screenshot: {destination}", file=sys.stderr)

        Qt.QTimer.singleShot(8000, capture)

    if args.quit_after is not None:
        Qt.QTimer.singleShot(max(1, int(args.quit_after * 1000)), radio.close)

    result = app.exec_()
    while not radio.stop_flowgraph():
        thread = radio.watch_thread
        if thread is not None:
            thread.wait(100)
        app.processEvents()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
