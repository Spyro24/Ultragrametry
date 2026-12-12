#!/usr/bin/env bash
# Start the Ultragrametry workbench and open it in the browser.
#
#   ./start.sh            # port 8765 (or the next free port)
#   ./start.sh 9000       # pick the port yourself
#   PORT=9000 ./start.sh
#   UG_NO_OPEN=1 ./start.sh   # do not open a browser
#
# Ctrl+C stops the server.

set -u

cd "$(dirname "$0")" || exit 1

PY=python3
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "error: python3 was not found in PATH" >&2
  exit 1
fi

# --- dependencies ---------------------------------------------------------
if ! "$PY" - <<'PY'
import importlib.util, sys
missing = [m for m in ("numpy", "scipy", "cv2") if importlib.util.find_spec(m) is None]
if missing:
    print("missing module(s): " + ", ".join(missing), file=sys.stderr)
    print("install them with:  pip install -r requirements.txt", file=sys.stderr)
    sys.exit(1)
PY
then
  exit 1
fi

# --- port -----------------------------------------------------------------
WANT="${1:-${PORT:-8765}}"
PORT="$("$PY" - "$WANT" <<'PY'
import socket, sys
start = int(sys.argv[1])
for port in range(start, start + 20):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", port))
        s.close()
        print(port)
        sys.exit(0)
    except OSError:
        s.close()
sys.exit(1)
PY
)" || { echo "error: no free port near $WANT" >&2; exit 1; }

URL="http://127.0.0.1:${PORT}/"
if [ "$PORT" != "$WANT" ]; then
  echo "port $WANT is busy, using $PORT"
fi

# --- server ---------------------------------------------------------------
"$PY" -u -m ug serve --host 127.0.0.1 --port "$PORT" --root . &
SRV=$!

cleanup() {
  trap - INT TERM EXIT
  kill "$SRV" 2>/dev/null
  wait "$SRV" 2>/dev/null
}
trap cleanup INT TERM EXIT

# --- wait until it answers ------------------------------------------------
if ! "$PY" - "$PORT" <<'PY'
import sys, time, urllib.request
port = sys.argv[1]
for _ in range(120):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as r:
            r.read(1)
        sys.exit(0)
    except Exception:
        time.sleep(0.25)
sys.exit(1)
PY
then
  echo "error: the server did not answer on port $PORT" >&2
  exit 1
fi

# --- open the browser -----------------------------------------------------
if [ -z "${UG_NO_OPEN:-}" ]; then
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 &
  elif command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c start "" "$URL" >/dev/null 2>&1 &
  else
    echo "open this address in your browser: $URL"
  fi
fi

echo
echo "Ultragrametry is running at $URL"
echo "press Ctrl+C to stop it"
echo

wait "$SRV"
