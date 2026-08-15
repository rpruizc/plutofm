#!/bin/zsh
set -eu

# Recordings, candidate evidence, and receiver identity stay private to this user.
umask 077

SCRIPT_DIR="${0:A:h}"
RADIOCONDA_ROOT="${PLUTOFM_ENV:-$HOME/radioconda}"
STATE_DIR="$SCRIPT_DIR/.state"

mkdir -p "$STATE_DIR/cache" "$STATE_DIR/config" "$STATE_DIR/matplotlib"
chmod 700 "$STATE_DIR"
export XDG_CACHE_HOME="$STATE_DIR/cache"
export XDG_CONFIG_HOME="$STATE_DIR/config"
export MPLCONFIGDIR="$STATE_DIR/matplotlib"
export PLUTOFM_STATE_DIR="$STATE_DIR"
export PATH="$RADIOCONDA_ROOT/bin:$PATH"

if [[ ! -x "$RADIOCONDA_ROOT/bin/python" ]]; then
    print -u2 "PlutoFM cannot find Radioconda at $RADIOCONDA_ROOT"
    exit 1
fi

DISCOVERED_URI="$("$RADIOCONDA_ROOT/bin/python" -c 'from gnuradio import iio; print(iio.get_pluto_uri())' 2>/dev/null || true)"
if [[ -n "$DISCOVERED_URI" ]]; then
    print "PlutoFM: discovered $DISCOVERED_URI"
    exec "$RADIOCONDA_ROOT/bin/python" "$SCRIPT_DIR/plutofm.py" --uri "$DISCOVERED_URI" "$@"
fi

print -u2 "PlutoFM: no Pluto found during the launcher scan; the app will retry and show diagnostics."
exec "$RADIOCONDA_ROOT/bin/python" "$SCRIPT_DIR/plutofm.py" "$@"
