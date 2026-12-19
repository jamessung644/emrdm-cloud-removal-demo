#!/bin/bash
# EMRDM cloud removal demo (macOS / Linux). The first run installs the packages and downloads the weights.
cd -- "$(dirname -- "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  for p in python3.11 python3.12 python3.13 python3.14 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY=$p; break; fi
  done
  [ -n "$PY" ] || { echo "Python 3.11 or newer is needed: https://www.python.org/downloads/"; exit 1; }
  "$PY" -m venv .venv || exit 1
fi
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt || exit 1
.venv/bin/python get_weights.py || exit 1
exec .venv/bin/python demo/app.py --open "$@"
