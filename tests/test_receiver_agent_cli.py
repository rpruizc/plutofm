from __future__ import annotations

import io
import os
import queue
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch


PLUTOFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUTOFM_ROOT))

from receiver_agent import (  # noqa: E402
    default_graph_factory,
    main,
    parse_args,
    receiver_metadata,
    safe_runtime_error,
    software_hashes,
    stop_graph,
)
from receiver_core import (  # noqa: E402
    PROTOCOL_NAME,
    LiveAudioTap,
    ReceiverError,
)


SESSION_ID = str(uuid.UUID(int=11))


def cli_arguments(**overrides: str) -> list[str]:
    arguments = {
        "--protocol": PROTOCOL_NAME,
        "--session-id": SESSION_ID,
        "--station-hz": "106900000",
        "--reference": "/tmp/reference.wav",
        "--reference-sha256": "a" * 64,
        "--spool-dir": "/tmp/receiver-spool",
    }
    arguments.update(overrides)
    return [item for pair in arguments.items() for item in pair]


class ParseArgsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stderr = patch.object(sys, "stderr", new=io.StringIO())
        self.stderr.start()
        self.addCleanup(self.stderr.stop)

    def assert_rejected(self, message: str, **overrides: str) -> None:
        with self.assertRaises(SystemExit) as caught:
            parse_args(cli_arguments(**overrides))

        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, sys.stderr.getvalue())

    def test_accepted_invocation_resolves_paths_and_normalizes_the_session_id(self) -> None:
        config = parse_args(
            cli_arguments(
                **{
                    "--session-id": SESSION_ID.upper(),
                    "--reference": "/tmp/./reference.wav",
                    "--event-fd": "7",
                    "--uri": "usb:1.4.5",
                }
            )
        )

        self.assertEqual(config.protocol, PROTOCOL_NAME)
        self.assertEqual(config.session_id, SESSION_ID)
        self.assertEqual(config.reference_path, Path("/tmp/reference.wav"))
        self.assertEqual(config.spool_dir, Path("/tmp/receiver-spool"))
        self.assertEqual(config.event_fd, 7)
        self.assertEqual(config.uri, "usb:1.4.5")

    def test_rejects_a_foreign_protocol(self) -> None:
        self.assert_rejected("--protocol must be", **{"--protocol": "rp-receiver-v2"})

    def test_rejects_a_non_uuid_session_id(self) -> None:
        self.assert_rejected("--session-id must be a UUID", **{"--session-id": "session-1"})

    def test_rejects_stations_outside_the_fm_band(self) -> None:
        for station_hz in ("87400000", "108000000"):
            with self.subTest(station_hz=station_hz):
                self.assert_rejected("inside the FM band", **{"--station-hz": station_hz})

    def test_rejects_relative_spool_directories(self) -> None:
        self.assert_rejected("--spool-dir must be an absolute path", **{"--spool-dir": "spool"})

    def test_rejects_malformed_reference_hashes(self) -> None:
        for digest in ("A" * 64, "a" * 63, "z" * 64):
            with self.subTest(digest=digest):
                self.assert_rejected(
                    "64 lowercase hexadecimal characters", **{"--reference-sha256": digest}
                )

    def test_rejects_standard_stream_event_descriptors(self) -> None:
        for event_fd in ("2", "256"):
            with self.subTest(event_fd=event_fd):
                self.assert_rejected("--event-fd must be", **{"--event-fd": event_fd})

    def test_rejects_unusable_uris(self) -> None:
        for uri in ("", "x" * 1_025, "usb:1.4.5\x00"):
            with self.subTest(uri=uri):
                self.assert_rejected("--uri is invalid", **{"--uri": uri})


class ReceiverMetadataTests(unittest.TestCase):
    def test_transport_is_classified_without_leaking_the_uri(self) -> None:
        cases = {
            "usb:1.4.5": "usb",
            "ip:192.0.2.1": "network",
            "local:": "local",
            "serial:/dev/ttyUSB0": "unknown",
        }
        for uri, connection in cases.items():
            with self.subTest(uri=uri):
                with patch("receiver_agent.subprocess.run") as run:
                    run.return_value.stdout = ""
                    metadata = receiver_metadata(uri)

                self.assertEqual(metadata["connection"], connection)
                self.assertEqual(metadata["type"], "ADALM-Pluto")
                self.assertNotIn(uri, str(metadata))

    def test_absent_uri_skips_iio_entirely(self) -> None:
        with patch("receiver_agent.subprocess.run") as run:
            metadata = receiver_metadata(None)

        run.assert_not_called()
        self.assertEqual(metadata["connection"], "unknown")
        self.assertIsNone(metadata["serial"])
        self.assertIsNone(metadata["firmwareVersion"])

    def test_identity_is_parsed_and_blank_values_stay_absent(self) -> None:
        with patch("receiver_agent.subprocess.run") as run:
            run.return_value.stdout = "\thw_serial: DEVICE-123\n\tfw_version:  \nno separator\n"
            metadata = receiver_metadata("usb:1.4.5")

        self.assertEqual(metadata["serial"], "DEVICE-123")
        self.assertIsNone(metadata["firmwareVersion"])

    def test_iio_failures_leave_identity_unknown(self) -> None:
        failures = [
            FileNotFoundError("iio_info"),
            PermissionError("iio_info"),
            subprocess.CalledProcessError(1, "iio_info"),
            subprocess.TimeoutExpired("iio_info", 10),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                with patch("receiver_agent.subprocess.run", side_effect=failure):
                    metadata = receiver_metadata("usb:1.4.5")

                self.assertIsNone(metadata["serial"])
                self.assertIsNone(metadata["firmwareVersion"])

    def test_falls_back_to_the_path_iio_info_when_none_is_bundled(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with patch.object(sys, "executable", str(Path(root) / "python")):
                with patch("receiver_agent.subprocess.run") as run:
                    run.return_value.stdout = ""
                    receiver_metadata("usb:1.4.5")

        self.assertEqual(run.call_args.args[0][0], "iio_info")

    def test_prefers_the_iio_info_bundled_beside_the_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            bundled = Path(root) / "iio_info"
            bundled.write_text("", encoding="utf-8")
            with patch.object(sys, "executable", str(Path(root) / "python")):
                with patch("receiver_agent.subprocess.run") as run:
                    run.return_value.stdout = ""
                    receiver_metadata("usb:1.4.5")

            self.assertEqual(run.call_args.args[0][0], str(bundled))


class RuntimeHelperTests(unittest.TestCase):
    def test_typed_receiver_errors_keep_their_code_and_message(self) -> None:
        error = ReceiverError("evidence-persistence-failed", "Candidate metadata could not be persisted.")

        self.assertEqual(
            safe_runtime_error(error),
            ("evidence-persistence-failed", "Candidate metadata could not be persisted."),
        )

    def test_unexpected_errors_are_reported_without_internal_detail(self) -> None:
        code, message = safe_runtime_error(KeyError("/private/spool/reference.wav"))

        self.assertEqual(code, "receiver-runtime-failed")
        self.assertNotIn("spool", message)

    def test_stop_graph_deactivates_the_tap_with_and_without_a_graph(self) -> None:
        class RecordingGraph:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def stop(self) -> None:
                self.calls.append("stop")

            def wait(self) -> None:
                self.calls.append("wait")

        tap = LiveAudioTap(queue.Queue())
        tap.set_active(True)
        stop_graph(None, tap)
        self.assertFalse(tap.active)

        tap.set_active(True)
        graph = RecordingGraph()
        stop_graph(graph, tap)

        self.assertFalse(tap.active)
        self.assertEqual(graph.calls, ["stop", "wait"])

    def test_software_hashes_cover_every_receive_only_module(self) -> None:
        hashes = software_hashes()

        self.assertEqual(
            sorted(hashes),
            [
                "gnuRadioVersion",
                "matcherSha256",
                "numpyVersion",
                "pythonVersion",
                "receiverAgentSha256",
                "receiverCoreSha256",
                "scipyVersion",
            ],
        )
        for key in ("receiverAgentSha256", "receiverCoreSha256", "matcherSha256"):
            self.assertRegex(hashes[key], r"^[0-9a-f]{64}$")

    def test_default_graph_factory_builds_the_fixed_receive_only_graph(self) -> None:
        tap = LiveAudioTap(queue.Queue())
        with patch("receiver_agent.PlutoReceiverGraph") as graph_class:
            graph = default_graph_factory(106_900_000, "usb:1.4.5", tap)

        graph_class.assert_called_once_with(station_hz=106_900_000, uri="usb:1.4.5", tap=tap)
        self.assertIs(graph, graph_class.return_value)


class MainTests(unittest.TestCase):
    def test_unavailable_event_descriptor_fails_before_any_receiver_work(self) -> None:
        closed_descriptor = os.open(os.devnull, os.O_WRONLY)
        os.close(closed_descriptor)
        arguments = cli_arguments(**{"--event-fd": str(max(3, closed_descriptor))})

        with patch("receiver_agent.run_agent") as run_agent:
            with patch.object(sys, "stderr", new=io.StringIO()) as stderr:
                status = main(arguments)

        run_agent.assert_not_called()
        self.assertEqual(status, 2)
        self.assertIn("is unavailable", stderr.getvalue())

    def test_session_runs_with_the_inherited_event_stream_and_stdin(self) -> None:
        read_descriptor, write_descriptor = os.pipe()
        self.addCleanup(os.close, read_descriptor)
        self.addCleanup(os.close, write_descriptor)
        arguments = cli_arguments(**{"--event-fd": str(write_descriptor)})

        with patch("receiver_agent.run_agent", return_value=0) as run_agent:
            status = main(arguments)

        self.assertEqual(status, 0)
        self.assertEqual(run_agent.call_args.kwargs["command_stream"], sys.stdin)
        self.assertTrue(run_agent.call_args.kwargs["install_signal_handlers"])
        self.assertTrue(run_agent.call_args.kwargs["event_stream"].closed)
        self.assertEqual(run_agent.call_args.args[0].session_id, SESSION_ID)


if __name__ == "__main__":
    unittest.main()
