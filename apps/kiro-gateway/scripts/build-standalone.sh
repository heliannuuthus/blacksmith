#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BUILD_DIR="$PROJECT_DIR/build/standalone"
VENV_DIR="$BUILD_DIR/venv"
PYTHON_BIN="${PYTHON_BIN:-/opt/homebrew/bin/python3.12}"
CONNECTOR_BIN="${CLOUDFLARED_BUILD_BINARY:-}"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python 3.10+ is required only to build the standalone artifact." >&2
  exit 1
fi

if [ -z "$CONNECTOR_BIN" ]; then
  CONNECTOR_BIN=$(command -v cloudflared || true)
fi
if [ -z "$CONNECTOR_BIN" ] || [ ! -x "$CONNECTOR_BIN" ]; then
  echo "Set CLOUDFLARED_BUILD_BINARY to the connector that should be embedded." >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --disable-pip-version-check --quiet \
  -r "$PROJECT_DIR/requirements.txt" \
  -r "$PROJECT_DIR/requirements-build.txt"

(
  cd "$PROJECT_DIR"
  CLOUDFLARED_BUILD_BINARY="$CONNECTOR_BIN" \
    "$VENV_DIR/bin/pyinstaller" --noconfirm --clean kiro-gateway.spec
)

echo "Standalone artifact: $PROJECT_DIR/dist/kiro-gateway"
