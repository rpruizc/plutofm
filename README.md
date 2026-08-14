# PlutoFM

PlutoFM is a receive-only broadcast FM radio built with GNU Radio for the ADALM-Pluto.

## Launch

Connect the Pluto by USB, wait for macOS to recognize it, connect an antenna to the Pluto **RX** port, then double-click **Launch PlutoFM.command**. If macOS asks, right-click the launcher once and choose **Open**.

The launcher scans for the connected Pluto and passes the discovered libiio URI to the app. It works over direct USB or an IIO network connection without a hardcoded IP address or USB port. You can still override discovery with `--uri`.

The radio starts at 106.9 MHz. Enter any station from 87.5 to 107.9 MHz or use forward/backward autoscan. The scan stops when the filtered channel reaches the adjustable signal threshold; the calibrated default is -38 dBFS. Audio uses the Mac's current default output device.

## Record an ad for Audacity

Tune the station, wait for the ad you want, then click **Start Recording**. Click **Stop Recording** when the ad has finished. PlutoFM shows the absolute path to the completed WAV file and also displays it in a confirmation dialog.

Recordings are 48 kHz, 16-bit, mono PCM WAV files saved in `.state/recordings/` beside the app. The recording is taken directly from the FM demodulator, before mute, volume, or Mac audio clock correction. Station tuning is locked until the recording stops.

Open the resulting WAV in Audacity, select the individual ad, and export that selection as another 48 kHz, 16-bit, mono WAV. Keep the original recording unchanged.

## Listen automatically for a known ad

The **Live Match** section uses the receiver's existing demodulated audio stream. It does not require you to remain at the radio or manually record every break.

1. Tune and remain on the station where the reference was recorded.
2. Click **Select Reference** and choose the individual WAV, MP3, FLAC, or M4A ad. `4aT.mp3` is selected automatically when it is present beside PlutoFM.
3. Click **Start Listening**. You may mute the speaker or change its volume; matching happens before both controls.
4. Leave PlutoFM open. Tuning and gain controls remain locked while it watches.
5. When a candidate is found, PlutoFM beeps and shows the candidate evidence path.
6. Click **Stop Listening** when the monitoring window is finished.

Candidate audio and a JSON provenance sidecar are saved under `.state/detections/`. The sidecar records the station frequency, receiver identity when available, timestamps, reference and evidence hashes, matcher version, fixed threshold, component scores, observed worker-queue discontinuities, and software hashes. Every listening run also writes a `watch_<session-id>.json` manifest when it stops, even when it found zero candidates or the receiver audio failed. The manifest records the stop reason, candidate count, tap drops, and the limits of the captured evidence.

Every automatic result is a **preliminary bench candidate**. It is not silently promoted to a verified occurrence or final RadioProof report. A later, independent over-the-air repeat is required to test detection honestly; searching the same recording used to cut the reference only proves pipeline wiring.

### Headless RadioProof receiver

`receiver_agent.py` is the supervised receiver used by the RadioProof server. It
does not open the PlutoFM desktop window, a Qt spectrum display, or a host audio
device. The server supplies a fixed station, an already-stored creative and its
SHA-256, a private spool directory, stdin for the stop command, and an inherited
file descriptor for versioned NDJSON events. The child cannot retune while the
session is running.

Its fixed hardware path is receive-only:

`Pluto RX → FM channel filter → WFM demodulator → bounded matcher tap`

Candidate WAV and JSON files are preliminary evidence. Only safe basenames and
hashes cross the child protocol; absolute storage and reference paths are never
sent to the browser.

For an offline wiring check:

```sh
./acoustic_matcher.py \
  --reference 4aT.mp3 \
  --capture PlutoFM_106.1MHz_20260811T194323_152811-0600.wav \
  --json
```

## Station memories

M1–M6 persist between launches in `.state/memories.json` beside the app:

- Click a memory to recall it.
- Click **Store Current**, then M1–M6, to overwrite that slot.
- Right-click a memory to clear it.

## Reception tip

The stock Pluto antenna is designed for higher frequencies and may receive FM poorly. A roughly 70–80 cm wire attached to the RX antenna connection is a much better starting point around 100 MHz. Never connect an unknown powered signal source directly to the Pluto.

## Signal path

`Pluto RX at 1.2 MS/s → 200 kHz channel filter / decimate to 240 kS/s → WFM demodulator → 48 kHz recording + elastic clock match → volume → Mac audio output`

The application also displays the full 1.2 MHz RF spectrum, waterfall history, demodulated audio waveform, and filtered-channel signal level.

## Safety boundary

This application instantiates a PlutoSDR source only. It contains no transmit sink and cannot transmit RF.

## Command line

```sh
./Launch\ PlutoFM.command --station 102.1
./Launch\ PlutoFM.command --station 97.5 --autoscan forward
./Launch\ PlutoFM.command --scan-threshold -42
```

Use `--no-audio` for a visual-only test. Diagnostic flags include `--screenshot` and `--quit-after`. `--uri` remains available for manual libiio URI selection.
