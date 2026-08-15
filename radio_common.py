"""Shared receive-only FM primitives for the desktop app and the headless agent.

This module must stay free of Qt, host audio, and transmit dependencies so the
supervised RadioProof receiver can import it.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from gnuradio import analog, gr, iio
from gnuradio import filter as gr_filter
from gnuradio.fft import window
from scipy import signal as scipy_signal

from acoustic_matcher import MATCH_RATE, MatchResult, find_matches

RF_RATE = 1_200_000
RF_DECIMATION = 5
QUAD_RATE = RF_RATE // RF_DECIMATION
AUDIO_DECIMATION = 5
AUDIO_RATE = QUAD_RATE // AUDIO_DECIMATION
CHANNEL_CUTOFF_HZ = 100_000
CHANNEL_TRANSITION_HZ = 25_000
DEFAULT_STATION_HZ = 106_900_000
DEFAULT_GAIN = 40
DEFAULT_GAIN_MODE = "slow_attack"
FM_MIN_HZ = 87_500_000
FM_MAX_HZ = 107_900_000
FM_MIN_MHZ = FM_MIN_HZ / 1_000_000
FM_MAX_MHZ = FM_MAX_HZ / 1_000_000
FM_STEP_MHZ = 0.2

WATCH_CHUNK_SECONDS = 5.0
WATCH_QUEUE_CHUNKS = 128
WATCH_EVIDENCE_PADDING_SECONDS = 2.0
WATCH_AUDIO_TIMEOUT_SECONDS = 3.0
DEDUPE_WINDOW_FRACTION = 0.8

CLOCK_SOURCE = "host-wall-clock-estimate-at-gnuradio-audio-callback"
TIME_BASIS = {
    "source": "host wall clock sampled at GNU Radio audio callback",
    "uncertaintyMs": None,
    "synchronizationOffsetMs": None,
}
SESSION_LIMITATIONS = [
    "No receiver-synchronized clock offset or uncertainty was measured.",
    "RF, device, and upstream SDR continuity are not independently instrumented.",
    "Only bounded candidate evidence is retained; this session cannot prove non-airing.",
]


def mhz_to_hz(frequency_mhz: float) -> int:
    return round(frequency_mhz * 1_000_000)


def hz_to_mhz(frequency_hz: int) -> float:
    return frequency_hz / 1_000_000


def atomic_write_json(
    path: Path,
    payload: dict[str, object],
    *,
    indent: int | None = None,
    private: bool = False,
) -> None:
    """Write JSON durably, replacing `path` only after the bytes reach disk."""

    if private:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600 if private else 0o644,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            json.dump(
                payload,
                destination,
                ensure_ascii=False,
                indent=indent,
                separators=None if indent else (",", ":"),
                allow_nan=False,
            )
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
        if private:
            os.chmod(path, 0o600)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def capture_health(*, gap: bool, failed: bool = False, started: bool = True) -> str:
    """Describe how completely a listening session captured demodulated audio."""

    if failed:
        return "failed"
    if not started:
        return "not-started"
    return "gap-observed" if gap else "no-tap-gap-observed"


def iio_info_executable() -> str:
    """Prefer the `iio_info` shipped beside the running interpreter."""

    bundled = Path(sys.executable).resolve().with_name("iio_info")
    return str(bundled) if bundled.is_file() else "iio_info"


def parse_iio_identity(output: str) -> tuple[str | None, str | None]:
    """Extract the serial and firmware version from `iio_info` output."""

    serial: str | None = None
    firmware: str | None = None
    for line in output.splitlines():
        key, separator, value = line.strip().partition(":")
        if not separator:
            continue
        if key == "hw_serial":
            serial = value.strip() or None
        elif key == "fw_version":
            firmware = value.strip() or None
    return serial, firmware


class BoundedAudioTap(gr.sync_block):
    """A bounded sink that never blocks GNU Radio's scheduler thread."""

    def __init__(
        self,
        output_queue: queue.Queue,
        *,
        name: str,
        sample_rate: int = AUDIO_RATE,
    ) -> None:
        gr.sync_block.__init__(self, name=name, in_sig=[np.float32], out_sig=[])
        self.output_queue = output_queue
        self.sample_rate = sample_rate
        self.active = False
        self.dropped_samples = 0
        self._reported_dropped_samples = 0
        self._lock = threading.Lock()

    def set_active(self, active: bool) -> None:
        with self._lock:
            self.active = active

    def deactivate(self) -> None:
        """Return only after every in-flight audio enqueue has finished."""

        with self._lock:
            self.active = False

    def deactivate_and_enqueue(self, marker: object) -> bool:
        """Stop production and place `marker` after every in-flight chunk."""

        with self._lock:
            self.active = False
            try:
                self.output_queue.put_nowait(marker)
            except queue.Full:
                return False
        return True

    def reset(self) -> None:
        with self._lock:
            self.active = False
            self.dropped_samples = 0
            self._reported_dropped_samples = 0
        while True:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                return

    def work(self, input_items: list[np.ndarray], output_items: list[np.ndarray]) -> int:
        del output_items
        samples = input_items[0]
        with self._lock:
            if not self.active:
                return len(samples)
            try:
                self.output_queue.put_nowait(
                    (
                        int(self.nitems_read(0)),
                        time.time() - len(samples) / self.sample_rate,
                        samples.copy(),
                    )
                )
            except queue.Full:
                self.dropped_samples += len(samples)
        return len(samples)

    def take_unreported_dropped_samples(self) -> tuple[int, int]:
        """Return total/new drops and atomically advance the reporting watermark."""

        with self._lock:
            total = self.dropped_samples
            newly_reported = total - self._reported_dropped_samples
            self._reported_dropped_samples = total
            return total, newly_reported


class ChunkAppend(NamedTuple):
    """How one tap chunk joined the sliding window."""

    discontinuity: bool
    missing_samples: int


class SlidingMatchWindow:
    """The bounded live audio window both matchers scan for a known creative."""

    def __init__(
        self,
        *,
        reference_duration_seconds: float,
        sample_rate: int = AUDIO_RATE,
        chunk_seconds: float = WATCH_CHUNK_SECONDS,
        padding_seconds: float = WATCH_EVIDENCE_PADDING_SECONDS,
    ) -> None:
        self.reference_duration_seconds = reference_duration_seconds
        self.sample_rate = sample_rate
        self.padding_seconds = padding_seconds
        self.samples = np.empty(0, dtype=np.float32)
        self.start_sample = 0
        self.start_epoch = 0.0
        self.expected_next_sample: int | None = None
        self.new_since_scan = 0
        self.minimum_scan_samples = round(chunk_seconds * sample_rate)
        self.maximum_samples = round(
            (reference_duration_seconds + 2 * padding_seconds + chunk_seconds) * sample_rate
        )

    @property
    def dedupe_window_seconds(self) -> float:
        return self.reference_duration_seconds * DEDUPE_WINDOW_FRACTION

    @property
    def dedupe_samples(self) -> int:
        return round(self.dedupe_window_seconds * self.sample_rate)

    @property
    def scan_ready(self) -> bool:
        return self.new_since_scan >= self.minimum_scan_samples

    @property
    def scan_pending(self) -> bool:
        return bool(self.new_since_scan)

    def append(self, first_sample: int, first_epoch: float, samples: np.ndarray) -> ChunkAppend:
        """Add one tap chunk and report any break in sample continuity."""

        discontinuity = (
            self.expected_next_sample is not None and first_sample != self.expected_next_sample
        )
        missing_samples = (
            max(0, first_sample - self.expected_next_sample)
            if discontinuity and self.expected_next_sample is not None
            else 0
        )
        if discontinuity:
            self.samples = np.empty(0, dtype=np.float32)
            self.new_since_scan = 0
        if self.samples.size == 0:
            self.start_sample = first_sample
            self.start_epoch = first_epoch
        self.samples = np.concatenate((self.samples, samples))
        self.expected_next_sample = first_sample + len(samples)
        self.new_since_scan += len(samples)
        self._trim()
        return ChunkAppend(discontinuity, missing_samples)

    def mark_scanned(self) -> None:
        self.new_since_scan = 0

    def observed_sample(self, offset_seconds: float) -> int:
        return self.start_sample + round(offset_seconds * self.sample_rate)

    def observed_epoch(self, offset_seconds: float) -> float:
        return self.start_epoch + offset_seconds

    def evidence_for(self, observed_sample: int) -> tuple[np.ndarray, int]:
        """Return padded candidate audio and the sample it starts at."""

        evidence_start = max(
            self.start_sample,
            observed_sample - round(self.padding_seconds * self.sample_rate),
        )
        evidence_end = min(
            self.start_sample + self.samples.size,
            observed_sample
            + round(
                (self.reference_duration_seconds + self.padding_seconds) * self.sample_rate
            ),
        )
        evidence = self.samples[
            evidence_start - self.start_sample : evidence_end - self.start_sample
        ].copy()
        return evidence, evidence_start

    def find_matches(
        self,
        reference_audio: np.ndarray,
        *,
        threshold: float,
        max_matches: int = 4,
    ) -> list[MatchResult]:
        """Match the window against the reference at the matcher's sample rate."""

        downsampled = scipy_signal.resample_poly(
            self.samples,
            MATCH_RATE,
            self.sample_rate,
        ).astype(np.float32)
        return find_matches(
            downsampled,
            reference_audio,
            threshold=threshold,
            max_matches=max_matches,
        )

    def _trim(self) -> None:
        if self.samples.size <= self.maximum_samples:
            return
        trim = self.samples.size - self.maximum_samples
        self.samples = self.samples[trim:]
        self.start_sample += trim
        self.start_epoch += trim / self.sample_rate


def build_pluto_source(
    *,
    uri: str,
    station_hz: int,
    gain: int = DEFAULT_GAIN,
    gain_mode: str = DEFAULT_GAIN_MODE,
    buffer_size: int = 0x8000,
) -> object:
    """Configure the receive-only Pluto source; no transmit API is touched."""

    source = iio.fmcomms2_source_fc32(uri, [True, True], buffer_size)
    source.set_len_tag_key("")
    source.set_frequency(station_hz)
    source.set_samplerate(RF_RATE)
    source.set_gain_mode(0, gain_mode)
    source.set_gain(0, float(gain))
    source.set_quadrature(True)
    source.set_rfdc(True)
    source.set_bbdc(True)
    source.set_filter_params("Auto", "", 0, 0)
    return source


def build_channel_filter() -> object:
    taps = gr_filter.firdes.low_pass(
        1.0,
        RF_RATE,
        CHANNEL_CUTOFF_HZ,
        CHANNEL_TRANSITION_HZ,
        window.WIN_HAMMING,
    )
    return gr_filter.fir_filter_ccc(RF_DECIMATION, taps)


def build_wfm_demodulator() -> object:
    return analog.wfm_rcv(quad_rate=QUAD_RATE, audio_decimation=AUDIO_DECIMATION)


def resolve_pluto_uri(uri: str | None = None) -> str:
    """Resolve one receive-only Pluto URI, or return an empty string."""

    return uri or iio.get_pluto_uri()
