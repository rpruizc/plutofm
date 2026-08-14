#!/Users/rudy/radioconda/bin/python
"""RadioProof's supervised, headless ADALM-Pluto receiver child."""

from __future__ import annotations

import argparse
import os
import platform
import queue
import re
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO

import numpy as np
import scipy
from gnuradio import gr

from acoustic_matcher import ALGORITHM_VERSION, DEFAULT_THRESHOLD, sha256_file
from receiver_core import (
    FM_MAX_HZ,
    FM_MIN_HZ,
    PROTOCOL_NAME,
    CommandReader,
    EventEmitter,
    LiveAudioTap,
    LiveMatcher,
    MatchSummary,
    PlutoReceiverGraph,
    ReceiverError,
    StopController,
    atomic_write_json,
    resolve_receiver_uri,
    utc_iso,
)


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GraphFactory = Callable[[int, str | None, LiveAudioTap], object]


@dataclass(frozen=True)
class AgentConfig:
    protocol: str
    session_id: str
    station_hz: int
    reference_path: Path
    reference_sha256: str
    spool_dir: Path
    event_fd: int = 3
    uri: str | None = None


def parse_args(argv: list[str] | None = None) -> AgentConfig:
    parser = argparse.ArgumentParser(
        description="Supervised receive-only RadioProof FM matcher",
    )
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--station-hz", required=True, type=int)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--spool-dir", required=True, type=Path)
    parser.add_argument("--event-fd", type=int, default=3)
    parser.add_argument("--uri")
    args = parser.parse_args(argv)

    if args.protocol != PROTOCOL_NAME:
        parser.error(f"--protocol must be {PROTOCOL_NAME}")
    try:
        parsed_session_id = uuid.UUID(args.session_id)
    except (ValueError, AttributeError):
        parser.error("--session-id must be a UUID")
    session_id = str(parsed_session_id)
    if not FM_MIN_HZ <= args.station_hz <= FM_MAX_HZ:
        parser.error("--station-hz must be inside the FM band")
    if not args.reference.is_absolute():
        parser.error("--reference must be an absolute path")
    if not args.spool_dir.is_absolute():
        parser.error("--spool-dir must be an absolute path")
    reference_sha256 = args.reference_sha256
    if not SHA256_PATTERN.fullmatch(reference_sha256):
        parser.error("--reference-sha256 must be 64 lowercase hexadecimal characters")
    if not 3 <= args.event_fd <= 255:
        parser.error("--event-fd must be an extra inherited file descriptor")
    if args.uri is not None and (not args.uri or len(args.uri) > 1_024 or "\x00" in args.uri):
        parser.error("--uri is invalid")

    return AgentConfig(
        protocol=args.protocol,
        session_id=session_id,
        station_hz=args.station_hz,
        reference_path=args.reference.resolve(),
        reference_sha256=reference_sha256,
        spool_dir=args.spool_dir.resolve(),
        event_fd=args.event_fd,
        uri=args.uri,
    )


def default_graph_factory(
    station_hz: int,
    uri: str | None,
    tap: LiveAudioTap,
) -> PlutoReceiverGraph:
    return PlutoReceiverGraph(station_hz=station_hz, uri=uri, tap=tap)


def software_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        "receiverAgentSha256": sha256_file(Path(__file__).resolve()),
        "receiverCoreSha256": sha256_file(root / "receiver_core.py"),
        "matcherSha256": sha256_file(root / "acoustic_matcher.py"),
        "pythonVersion": platform.python_version(),
        "gnuRadioVersion": gr.version(),
        "numpyVersion": np.__version__,
        "scipyVersion": scipy.__version__,
    }


def receiver_metadata(uri: str | None) -> dict[str, object]:
    """Collect receiver identity while keeping the local transport URI private."""

    metadata: dict[str, object] = {
        "type": "ADALM-Pluto",
        "connection": (
            "usb" if uri and uri.startswith("usb:")
            else "network" if uri and uri.startswith("ip:")
            else "local" if uri and uri.startswith("local:")
            else "unknown"
        ),
        "serial": None,
        "firmwareVersion": None,
    }
    if not uri:
        return metadata
    bundled_iio_info = Path(sys.executable).resolve().with_name("iio_info")
    iio_info_executable = (
        str(bundled_iio_info) if bundled_iio_info.is_file() else "iio_info"
    )
    try:
        completed = subprocess.run(
            [iio_info_executable, "-u", uri],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return metadata
    for line in completed.stdout.splitlines():
        key, separator, value = line.strip().partition(":")
        if not separator:
            continue
        if key == "hw_serial":
            metadata["serial"] = value.strip() or None
        elif key == "fw_version":
            metadata["firmwareVersion"] = value.strip() or None
    return metadata


def safe_runtime_error(error: BaseException) -> tuple[str, str]:
    if isinstance(error, ReceiverError):
        return error.code, str(error)
    return "receiver-runtime-failed", "Receiver process failed unexpectedly."


def stop_graph(graph: object | None, tap: LiveAudioTap) -> None:
    tap.deactivate()
    if graph is None:
        return
    graph.stop()
    graph.wait()


def write_manifest(
    *,
    config: AgentConfig,
    state: str,
    started_at: str,
    stopped_at: str,
    controller: StopController,
    matcher: LiveMatcher,
    summary: MatchSummary | None,
    software: dict[str, str],
    receiver: dict[str, object],
    error: tuple[str, str] | None,
) -> tuple[str, str]:
    manifest_file = f"receiver_session_{config.session_id}.json"
    manifest_path = config.spool_dir / manifest_file
    tap_dropped_samples = (
        summary.tap_dropped_samples if summary is not None else matcher.tap.dropped_samples
    )
    discontinuity_samples = (
        summary.worker_queue_discontinuity_samples
        if summary is not None
        else matcher.worker_queue_discontinuity_samples
    )
    candidate_count = summary.candidate_count if summary is not None else matcher.candidate_count
    first_audio_at = summary.first_audio_at if summary is not None else matcher.first_audio_at
    capture_health = (
        "failed"
        if state == "failed"
        else "not-started"
        if first_audio_at is None
        else "gap-observed"
        if tap_dropped_samples or discontinuity_samples
        else "no-tap-gap-observed"
    )
    payload: dict[str, object] = {
        "v": 1,
        "protocol": PROTOCOL_NAME,
        "sessionId": config.session_id,
        "state": state,
        "completionReason": controller.reason or (error[0] if error else "worker-ended"),
        "error": {"code": error[0], "message": error[1]} if error else None,
        "startedAt": started_at,
        "firstAudioAt": first_audio_at,
        "stopRequestedAt": controller.requested_at,
        "stoppedAt": stopped_at,
        "stationFrequencyHz": config.station_hz,
        "referenceSha256": config.reference_sha256,
        "algorithm": ALGORITHM_VERSION,
        "threshold": DEFAULT_THRESHOLD,
        "preliminaryCandidateCount": candidate_count,
        "tapDroppedSamples": tap_dropped_samples,
        "workerQueueDiscontinuitySamples": discontinuity_samples,
        "captureHealth": capture_health,
        "continuousRawCapturePreserved": False,
        "absenceInferencePermitted": False,
        "software": software,
        "receiver": receiver,
        "timeBasis": {
            "source": "host wall clock sampled at GNU Radio audio callback",
            "uncertaintyMs": None,
            "synchronizationOffsetMs": None,
        },
        "limitations": [
            "No receiver-synchronized clock offset or uncertainty was measured.",
            "RF, device, and upstream SDR continuity are not independently instrumented.",
            "Only bounded candidate evidence is retained; this session cannot prove non-airing.",
        ],
    }
    atomic_write_json(manifest_path, payload)
    return manifest_file, sha256_file(manifest_path)


def run_agent(
    config: AgentConfig,
    *,
    event_stream: TextIO,
    command_stream: TextIO | None,
    graph_factory: GraphFactory = default_graph_factory,
    install_signal_handlers: bool = False,
    audio_timeout_seconds: float = 3.0,
) -> int:
    """Run one receiver session; injectable streams/graph keep tests hardware-free."""

    emitter = EventEmitter(event_stream, config.session_id)
    started_at = utc_iso()
    try:
        config.spool_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(config.spool_dir, 0o700)
        software = software_hashes()
    except OSError:
        emitter.emit(
            "fatal",
            {
                "code": "receiver-initialization-failed",
                "message": "Receiver storage or software provenance could not be initialized.",
                "startedAt": started_at,
                "firstAudioAt": None,
                "stoppedAt": utc_iso(),
            },
        )
        return 1

    audio_queue: queue.Queue = queue.Queue(maxsize=128)
    tap = LiveAudioTap(audio_queue)
    tap.reset()
    controller = StopController(tap=tap, audio_queue=audio_queue)
    graph: object | None = None
    summary: MatchSummary | None = None
    receiver: dict[str, object] = receiver_metadata(config.uri)
    matcher = LiveMatcher(
        session_id=config.session_id,
        reference_path=config.reference_path,
        expected_reference_sha256=config.reference_sha256,
        audio_queue=audio_queue,
        tap=tap,
        spool_dir=config.spool_dir,
        station_hz=config.station_hz,
        started_at=started_at,
        software_hashes=software,
        emit=emitter.emit,
        audio_timeout_seconds=audio_timeout_seconds,
    )

    previous_handlers: dict[int, object] = {}
    if install_signal_handlers:
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signal_number] = signal.getsignal(signal_number)

            def handle_signal(
                received_signal: int,
                _frame: object,
                *,
                current_controller: StopController = controller,
            ) -> None:
                current_controller.request_stop(
                    f"signal-{signal.Signals(received_signal).name.lower()}",
                    fatal_error=(
                        "controller-signal",
                        "Receiver process was terminated by its supervisor.",
                    ),
                )

            signal.signal(signal_number, handle_signal)

    try:
        if command_stream is not None:
            CommandReader(command_stream, config.session_id, controller).start()
        reference = matcher.prepare_reference()
        resolved_uri = config.uri
        if not controller.requested and graph_factory is default_graph_factory:
            resolved_uri = resolve_receiver_uri(config.uri)
            receiver = receiver_metadata(resolved_uri)
        emitter.emit(
            "prepared",
            {
                "referenceSha256": reference.sha256,
                "referenceDurationSeconds": round(reference.duration_seconds, 6),
                "algorithm": ALGORITHM_VERSION,
                "threshold": DEFAULT_THRESHOLD,
                "stationFrequencyHz": config.station_hz,
                "software": software,
                "receiverMetadata": receiver,
            },
        )

        if not controller.requested:
            graph = graph_factory(config.station_hz, resolved_uri, tap)
            tap.set_active(True)
            graph.start()

        summary = matcher.run(reference)
        if controller.fatal_error is not None:
            raise ReceiverError(*controller.fatal_error)
        if not controller.requested:
            raise ReceiverError(
                "audio-ended-unexpectedly",
                "Receiver audio ended without a controller stop request.",
            )

        # The matcher has consumed the sentinel, including every chunk that
        # preceded it. Stop the scheduler only after that tail boundary.
        stop_graph(graph, tap)
        graph = None

        stopped_at = utc_iso()
        manifest_file, manifest_hash = write_manifest(
            config=config,
            state="completed",
            started_at=started_at,
            stopped_at=stopped_at,
            controller=controller,
            matcher=matcher,
            summary=summary,
            software=software,
            receiver=receiver,
            error=None,
        )
        emitter.emit(
            "stopped",
            {
                "reason": controller.reason,
                "startedAt": started_at,
                "firstAudioAt": summary.first_audio_at,
                "stopRequestedAt": controller.requested_at,
                "stoppedAt": stopped_at,
                "preliminaryCandidateCount": summary.candidate_count,
                "tapDroppedSamples": summary.tap_dropped_samples,
                "workerQueueDiscontinuitySamples": (
                    summary.worker_queue_discontinuity_samples
                ),
                "captureHealth": (
                    "not-started"
                    if summary.first_audio_at is None
                    else "gap-observed"
                    if summary.tap_dropped_samples
                    or summary.worker_queue_discontinuity_samples
                    else "no-tap-gap-observed"
                ),
                "manifestFile": manifest_file,
                "manifestSha256": manifest_hash,
                "absenceInferencePermitted": False,
            },
        )
        return 0
    except BaseException as error:
        try:
            stop_graph(graph, tap)
        except BaseException as stop_error:
            print(f"receiver_agent: flowgraph shutdown failed: {stop_error}", file=sys.stderr)
        code, message = safe_runtime_error(error)
        stopped_at = utc_iso()
        manifest_payload: dict[str, object] = {}
        try:
            manifest_file, manifest_hash = write_manifest(
                config=config,
                state="failed",
                started_at=started_at,
                stopped_at=stopped_at,
                controller=controller,
                matcher=matcher,
                summary=summary,
                software=software,
                receiver=receiver,
                error=(code, message),
            )
            manifest_payload = {
                "manifestFile": manifest_file,
                "manifestSha256": manifest_hash,
            }
        except BaseException as manifest_error:
            print(f"receiver_agent: session manifest failed: {manifest_error}", file=sys.stderr)
        try:
            emitter.emit(
                "fatal",
                {
                    "code": code,
                    "message": message,
                    "startedAt": started_at,
                    "firstAudioAt": matcher.first_audio_at,
                    "stoppedAt": stopped_at,
                    **manifest_payload,
                },
            )
        except BaseException as emit_error:
            print(f"receiver_agent: fatal event could not be emitted: {emit_error}", file=sys.stderr)
        print(f"receiver_agent: {code}: {message}", file=sys.stderr)
        return 2 if code.startswith("command-") or code.startswith("invalid-command") or code == "controller-eof" else 1
    finally:
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    try:
        event_descriptor = os.dup(config.event_fd)
        event_stream = os.fdopen(event_descriptor, "w", encoding="utf-8", buffering=1)
    except OSError as error:
        print(f"receiver_agent: event fd {config.event_fd} is unavailable: {error}", file=sys.stderr)
        return 2
    try:
        return run_agent(
            config,
            event_stream=event_stream,
            command_stream=sys.stdin,
            install_signal_handlers=True,
        )
    finally:
        event_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
