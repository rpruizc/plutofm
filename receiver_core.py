#!/usr/bin/env python3
"""Headless, receive-only FM capture and known-creative matching primitives.

This module deliberately has no Qt, qtgui, or audio-output dependency.  The
only hardware graph it exposes is an ADALM-Pluto receive source followed by FM
demodulation and a bounded, non-blocking audio tap.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TextIO

import numpy as np
from gnuradio import gr

from acoustic_matcher import (
    ALGORITHM_VERSION,
    DEFAULT_THRESHOLD,
    MatcherError,
    decode_audio,
    sha256_file,
    validate_reference,
    write_pcm16_wav,
)
from radio_common import (
    AUDIO_RATE,
    CLOCK_SOURCE,
    DEDUPE_WINDOW_FRACTION,
    DEFAULT_GAIN,
    FM_MAX_HZ,
    FM_MIN_HZ,
    WATCH_AUDIO_TIMEOUT_SECONDS,
    WATCH_CHUNK_SECONDS,
    BoundedAudioTap,
    SlidingMatchWindow,
    build_channel_filter,
    build_pluto_source,
    build_wfm_demodulator,
    resolve_pluto_uri,
)
from radio_common import atomic_write_json as _write_json


PROTOCOL_VERSION = 1
PROTOCOL_NAME = "rp-receiver-v1"
EVENT_TYPES = frozenset(
    {"prepared", "listening", "heartbeat", "candidate", "degraded", "stopped", "fatal"}
)

AudioChunk = tuple[int, float, np.ndarray]
END_OF_AUDIO = object()
AudioQueueItem = AudioChunk | object
EventCallback = Callable[[str, dict[str, object]], None]


class ReceiverError(RuntimeError):
    """An expected receiver failure with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def utc_iso(epoch: float | None = None) -> str:
    moment = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else datetime.now(timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    """Write private JSON durably enough for a local process handoff."""

    _write_json(path, payload, private=True)


class EventEmitter:
    """Serialize versioned receiver events to one NDJSON stream."""

    def __init__(self, stream: TextIO, session_id: str) -> None:
        self._stream = stream
        self._session_id = session_id
        self._sequence = 0
        self._lock = threading.Lock()

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence

    def emit(self, event_type: str, payload: dict[str, object] | None = None) -> int:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Unsupported receiver event type: {event_type}")
        payload = payload or {}
        reserved = {"v", "sessionId", "seq", "at", "type"}.intersection(payload)
        if reserved:
            raise ValueError(f"Event payload uses reserved keys: {sorted(reserved)}")
        with self._lock:
            self._sequence += 1
            event = {
                "v": PROTOCOL_VERSION,
                "sessionId": self._session_id,
                "seq": self._sequence,
                "at": utc_iso(),
                "type": event_type,
                **payload,
            }
            line = json.dumps(
                event,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            self._stream.write(line + "\n")
            self._stream.flush()
            return self._sequence


class LiveAudioTap(BoundedAudioTap):
    """The headless receiver's bounded demodulated-audio sink."""

    def __init__(self, output_queue: queue.Queue[AudioQueueItem]) -> None:
        super().__init__(output_queue, name="RadioProof live matcher tap")


class StopController:
    """Serialize stop ownership and append the tail marker outside the flowgraph."""

    def __init__(
        self,
        *,
        tap: LiveAudioTap,
        audio_queue: queue.Queue[AudioQueueItem],
    ) -> None:
        self._tap = tap
        self._audio_queue = audio_queue
        self._lock = threading.Lock()
        self._requested = threading.Event()
        self._end_enqueued = threading.Event()
        self.reason: str | None = None
        self.requested_at: str | None = None
        self.fatal_error: tuple[str, str] | None = None

    @property
    def requested(self) -> bool:
        return self._requested.is_set()

    @property
    def end_enqueued(self) -> bool:
        return self._end_enqueued.is_set()

    def request_stop(
        self,
        reason: str,
        *,
        fatal_error: tuple[str, str] | None = None,
    ) -> bool:
        with self._lock:
            if self._requested.is_set():
                # A supervisor signal after a graceful stop deadline is an
                # escalation, not a second stop.  Preserve that terminal fact
                # so the session cannot be reported as normally completed.
                if fatal_error is not None and self.fatal_error is None:
                    self.fatal_error = fatal_error
                return False
            self.reason = reason
            self.requested_at = utc_iso()
            self.fatal_error = fatal_error
            self._requested.set()

        # deactivate() shares the tap's work lock. Once it returns, no audio
        # producer can enqueue behind the end marker.
        self._tap.deactivate()
        threading.Thread(
            target=self._enqueue_end_marker,
            name="receiver-tail-marker",
            daemon=True,
        ).start()
        return True

    def _enqueue_end_marker(self) -> None:
        self._audio_queue.put(END_OF_AUDIO)
        self._end_enqueued.set()


class CommandReader:
    """Read the single controller command channel without blocking matching."""

    MAX_LINE_BYTES = 4_096
    _ALLOWED_KEYS = {"v", "command", "sessionId", "reason"}

    def __init__(self, stream: TextIO, session_id: str, controller: StopController) -> None:
        self._stream = stream
        self._session_id = session_id
        self._controller = controller
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run,
            name="receiver-command-reader",
            daemon=True,
        )
        self._thread.start()

    def _fail(self, code: str, message: str) -> None:
        self._controller.request_stop(
            "protocol-error",
            fatal_error=(code, message),
        )

    def _run(self) -> None:
        try:
            line = self._stream.readline(self.MAX_LINE_BYTES + 1)
        except (OSError, ValueError):
            self._fail("command-channel-read-failed", "Receiver command channel could not be read.")
            return
        if line == "":
            self._fail("controller-eof", "Receiver controller disconnected before requesting stop.")
            return
        if len(line.encode("utf-8")) > self.MAX_LINE_BYTES:
            self._fail("command-too-large", "Receiver command exceeded the protocol limit.")
            return
        try:
            command = json.loads(line)
        except (json.JSONDecodeError, UnicodeError):
            self._fail("invalid-command-json", "Receiver command was not valid JSON.")
            return
        if not isinstance(command, dict) or set(command) != self._ALLOWED_KEYS:
            self._fail("invalid-command-shape", "Receiver command did not match rp-receiver-v1.")
            return
        if type(command["v"]) is not int or command["v"] != PROTOCOL_VERSION:
            self._fail("invalid-command-version", "Receiver command version was not supported.")
            return
        if command["command"] != "stop":
            self._fail("invalid-command-name", "Only the stop receiver command is supported.")
            return
        if command["sessionId"] != self._session_id:
            self._fail("command-session-mismatch", "Receiver command session did not match.")
            return
        reason = command["reason"]
        if (
            not isinstance(reason, str)
            or not 1 <= len(reason) <= 80
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-" for character in reason)
        ):
            self._fail("invalid-command-reason", "Receiver stop reason was invalid.")
            return
        self._controller.request_stop(reason)


@dataclass(frozen=True)
class ReferenceInfo:
    sha256: str
    duration_seconds: float
    audio: np.ndarray


@dataclass(frozen=True)
class MatchSummary:
    first_audio_at: str | None
    candidate_count: int
    tap_dropped_samples: int
    worker_queue_discontinuity_samples: int
    listened_seconds: float


class LiveMatcher:
    """Qt-independent live known-creative matching session."""

    def __init__(
        self,
        *,
        session_id: str,
        reference_path: Path,
        expected_reference_sha256: str,
        audio_queue: queue.Queue[AudioQueueItem],
        tap: LiveAudioTap,
        spool_dir: Path,
        station_hz: int,
        started_at: str,
        software_hashes: dict[str, str],
        emit: EventCallback,
        threshold: float = DEFAULT_THRESHOLD,
        audio_timeout_seconds: float = WATCH_AUDIO_TIMEOUT_SECONDS,
        heartbeat_interval_seconds: float = WATCH_CHUNK_SECONDS,
    ) -> None:
        self.session_id = session_id
        self.reference_path = reference_path
        self.expected_reference_sha256 = expected_reference_sha256
        self.audio_queue = audio_queue
        self.tap = tap
        self.spool_dir = spool_dir
        self.station_hz = station_hz
        self.started_at = started_at
        self.software_hashes = dict(software_hashes)
        self.emit = emit
        self.threshold = threshold
        self.audio_timeout_seconds = max(0.01, audio_timeout_seconds)
        self.heartbeat_interval_seconds = max(0.1, heartbeat_interval_seconds)
        self.candidate_count = 0
        self.first_audio_at: str | None = None
        self.worker_queue_discontinuity_samples = 0
        self.listened_seconds = 0.0

    def prepare_reference(self) -> ReferenceInfo:
        if not self.reference_path.is_file():
            raise ReceiverError("reference-unavailable", "Reference file is unavailable.")
        try:
            reference_hash_before = sha256_file(self.reference_path)
        except OSError as error:
            raise ReceiverError("reference-unavailable", "Reference file could not be read.") from error
        if reference_hash_before != self.expected_reference_sha256:
            raise ReceiverError("reference-hash-mismatch", "Reference file hash did not match the request.")
        try:
            reference_audio = decode_audio(self.reference_path)
            reference_duration = validate_reference(reference_audio)
            reference_hash_after = sha256_file(self.reference_path)
        except (MatcherError, OSError) as error:
            raise ReceiverError(
                "reference-invalid",
                "Reference audio could not be decoded or validated.",
            ) from error
        if reference_hash_after != reference_hash_before:
            raise ReceiverError("reference-changed", "Reference file changed while it was prepared.")
        return ReferenceInfo(
            sha256=reference_hash_after,
            duration_seconds=reference_duration,
            audio=reference_audio,
        )

    def run(self, reference: ReferenceInfo) -> MatchSummary:
        window = SlidingMatchWindow(reference_duration_seconds=reference.duration_seconds)
        first_input_sample: int | None = None
        last_detection_sample = -10**18
        last_audio_monotonic = time.monotonic()
        last_heartbeat_monotonic = time.monotonic()
        latest_best_score = 0.0
        announced_listening = False

        while True:
            try:
                item = self.audio_queue.get(timeout=min(0.25, self.audio_timeout_seconds))
            except queue.Empty:
                if time.monotonic() - last_audio_monotonic <= self.audio_timeout_seconds:
                    continue
                if announced_listening:
                    raise ReceiverError(
                        "receiver-audio-stalled",
                        "Receiver audio stopped; no absence result was inferred.",
                    )
                raise ReceiverError(
                    "receiver-audio-timeout",
                    "Receiver audio did not start; no absence result was inferred.",
                )

            if item is END_OF_AUDIO:
                break
            if not isinstance(item, tuple) or len(item) != 3:
                raise ReceiverError("invalid-audio-item", "Receiver produced an invalid audio item.")

            first_sample, first_sample_epoch, samples = item
            if not isinstance(samples, np.ndarray) or samples.dtype != np.float32:
                raise ReceiverError("invalid-audio-item", "Receiver produced invalid audio samples.")
            last_audio_monotonic = time.monotonic()
            if not announced_listening:
                self.first_audio_at = utc_iso(first_sample_epoch)
                self.emit(
                    "listening",
                    {
                        "firstAudioAt": self.first_audio_at,
                        "stationFrequencyHz": self.station_hz,
                    },
                )
                announced_listening = True
                first_input_sample = first_sample
            tap_dropped_samples, newly_dropped_samples = (
                self.tap.take_unreported_dropped_samples()
            )
            if newly_dropped_samples:
                self.emit(
                    "degraded",
                    {
                        "code": "matcher-queue-overflow",
                        "message": "Live matcher queue dropped demodulated audio.",
                        "tapDroppedSamples": tap_dropped_samples,
                        "workerQueueDiscontinuitySamples": (
                            self.worker_queue_discontinuity_samples
                        ),
                    },
                )

            appended = window.append(first_sample, first_sample_epoch, samples)
            if appended.discontinuity:
                self.worker_queue_discontinuity_samples += appended.missing_samples
                self.emit(
                    "degraded",
                    {
                        "code": "audio-discontinuity",
                        "message": "Demodulated audio continuity was interrupted.",
                        "tapDroppedSamples": self.tap.dropped_samples,
                        "workerQueueDiscontinuitySamples": self.worker_queue_discontinuity_samples,
                    },
                )
            if first_input_sample is not None:
                self.listened_seconds = max(
                    0.0,
                    (window.expected_next_sample - first_input_sample) / AUDIO_RATE,
                )

            if not window.scan_ready:
                if time.monotonic() - last_heartbeat_monotonic >= self.heartbeat_interval_seconds:
                    self._emit_heartbeat(latest_best_score)
                    last_heartbeat_monotonic = time.monotonic()
                continue
            window.mark_scanned()
            last_detection_sample, latest_best_score = self._scan_window(
                window=window,
                reference=reference,
                last_detection_sample=last_detection_sample,
            )
            last_heartbeat_monotonic = time.monotonic()

        if announced_listening and window.scan_pending:
            self._scan_window(
                window=window,
                reference=reference,
                last_detection_sample=last_detection_sample,
            )

        tap_dropped_samples, newly_dropped_samples = (
            self.tap.take_unreported_dropped_samples()
        )
        if newly_dropped_samples:
            self.emit(
                "degraded",
                {
                    "code": "matcher-queue-overflow",
                    "message": "Live matcher queue dropped demodulated audio.",
                    "tapDroppedSamples": tap_dropped_samples,
                    "workerQueueDiscontinuitySamples": (
                        self.worker_queue_discontinuity_samples
                    ),
                },
            )

        return MatchSummary(
            first_audio_at=self.first_audio_at,
            candidate_count=self.candidate_count,
            tap_dropped_samples=self.tap.dropped_samples,
            worker_queue_discontinuity_samples=self.worker_queue_discontinuity_samples,
            listened_seconds=self.listened_seconds,
        )

    def _scan_window(
        self,
        *,
        window: SlidingMatchWindow,
        reference: ReferenceInfo,
        last_detection_sample: int,
    ) -> tuple[int, float]:
        try:
            matches = window.find_matches(reference.audio, threshold=self.threshold)
        except (MatcherError, ValueError) as error:
            raise ReceiverError("matcher-failed", "Live audio could not be matched safely.") from error

        best_score = max((match.score for match in matches), default=0.0)
        self._emit_heartbeat(best_score)

        for match in matches:
            observed_sample = window.observed_sample(match.offset_seconds)
            if observed_sample - last_detection_sample < window.dedupe_samples:
                continue
            evidence, evidence_start = window.evidence_for(observed_sample)
            payload = self._save_candidate(
                evidence=evidence,
                reference=reference,
                observed_sample=observed_sample,
                evidence_start_sample=evidence_start,
                observed_epoch=window.observed_epoch(match.offset_seconds),
                match=match,
            )
            last_detection_sample = observed_sample
            self.candidate_count += 1
            self.emit("candidate", payload)
        return last_detection_sample, float(best_score)

    def _emit_heartbeat(self, best_score: float) -> None:
        self.emit(
            "heartbeat",
            {
                "listenedSeconds": round(self.listened_seconds, 3),
                "bestScore": round(float(best_score), 6),
                "tapDroppedSamples": self.tap.dropped_samples,
                "workerQueueDiscontinuitySamples": self.worker_queue_discontinuity_samples,
                "preliminaryCandidateCount": self.candidate_count,
            },
        )

    def _save_candidate(
        self,
        *,
        evidence: np.ndarray,
        reference: ReferenceInfo,
        observed_sample: int,
        evidence_start_sample: int,
        observed_epoch: float,
        match: object,
    ) -> dict[str, object]:
        observed_at = utc_iso(observed_epoch)
        identifier = datetime.fromtimestamp(observed_epoch, tz=timezone.utc).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        candidate_number = self.candidate_count + 1
        stem = f"candidate_{candidate_number:06d}_{identifier}"
        evidence_file = f"{stem}.wav"
        sidecar_file = f"{stem}.json"
        evidence_path = self.spool_dir / evidence_file
        sidecar_path = self.spool_dir / sidecar_file
        dedupe_key = hashlib.sha256(
            (
                f"{self.session_id}:{self.station_hz}:{reference.sha256}:"
                f"{observed_sample}"
            ).encode("utf-8")
        ).hexdigest()
        try:
            write_pcm16_wav(evidence_path, evidence, sample_rate=AUDIO_RATE)
            os.chmod(evidence_path, 0o600)
            evidence_hash = sha256_file(evidence_path)
        except OSError as error:
            raise ReceiverError(
                "evidence-persistence-failed",
                "Candidate evidence could not be persisted.",
            ) from error

        capture_health = (
            "degraded"
            if self.tap.dropped_samples or self.worker_queue_discontinuity_samples
            else "no-tap-gap-observed"
        )
        payload: dict[str, object] = {
            "state": "preliminary",
            "observedAt": observed_at,
            "stationFrequencyHz": self.station_hz,
            "algorithm": ALGORITHM_VERSION,
            "threshold": self.threshold,
            "score": round(float(match.score), 6),
            "spectralScore": round(float(match.spectral_score), 6),
            "deltaScore": round(float(match.delta_score), 6),
            "referenceSha256": reference.sha256,
            "referenceDurationSeconds": round(reference.duration_seconds, 6),
            "observedSample": observed_sample,
            "evidenceStartSample": evidence_start_sample,
            "evidenceFile": evidence_file,
            "sidecarFile": sidecar_file,
            "mediaType": "audio/wav",
            "evidenceSha256": evidence_hash,
            "evidenceDurationSeconds": round(evidence.size / AUDIO_RATE, 6),
            "sampleRate": AUDIO_RATE,
            "tapDroppedSamplesBeforeCandidate": self.tap.dropped_samples,
            "workerQueueDiscontinuitySamplesBeforeCandidate": (
                self.worker_queue_discontinuity_samples
            ),
            "captureHealth": capture_health,
            "dedupeKey": dedupe_key,
            "dedupeWindowSeconds": round(
                reference.duration_seconds * DEDUPE_WINDOW_FRACTION, 6
            ),
            "clockSource": CLOCK_SOURCE,
            "clockOffsetMs": None,
            "timeUncertaintyMs": None,
            "software": self.software_hashes,
        }
        sidecar: dict[str, object] = {
            "v": PROTOCOL_VERSION,
            "protocol": PROTOCOL_NAME,
            "sessionId": self.session_id,
            "state": "preliminary",
            "watchStartedAt": self.started_at,
            **payload,
            "absenceInferencePermitted": False,
        }
        try:
            atomic_write_json(sidecar_path, sidecar)
            sidecar_hash = sha256_file(sidecar_path)
        except OSError as error:
            try:
                evidence_path.unlink()
            except OSError:
                pass
            raise ReceiverError(
                "evidence-persistence-failed",
                "Candidate metadata could not be persisted.",
            ) from error
        payload["sidecarSha256"] = sidecar_hash
        return payload


class PlutoReceiverGraph(gr.top_block):
    """A fixed-frequency ADALM-Pluto receive-only FM flowgraph."""

    def __init__(
        self,
        *,
        station_hz: int,
        tap: LiveAudioTap,
        uri: str | None = None,
        gain: int = DEFAULT_GAIN,
    ) -> None:
        if not FM_MIN_HZ <= station_hz <= FM_MAX_HZ:
            raise ReceiverError("invalid-station", "Station frequency is outside the FM band.")
        gr.top_block.__init__(self, "RadioProof headless FM receiver")
        receiver_uri = resolve_receiver_uri(uri)
        self.receiver_uri = receiver_uri

        # `build_pluto_source` builds the RX source.  This graph intentionally
        # has no fmcomms2 sink, transmit API, Qt sink, or host audio sink.
        self.source = build_pluto_source(
            uri=receiver_uri,
            station_hz=station_hz,
            gain=gain,
        )
        self.channel_filter = build_channel_filter()
        self.demodulator = build_wfm_demodulator()
        self.connect(self.source, self.channel_filter)
        self.connect(self.channel_filter, self.demodulator)
        self.connect(self.demodulator, tap)


def resolve_receiver_uri(uri: str | None = None) -> str:
    """Resolve one receive-only Pluto URI without exposing it to the web client."""

    receiver_uri = resolve_pluto_uri(uri)
    if not receiver_uri:
        raise ReceiverError("receiver-unavailable", "No ADALM-Pluto receiver was discovered.")
    return receiver_uri
