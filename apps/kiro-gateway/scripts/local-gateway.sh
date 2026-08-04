#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
DATA_DIR="$PROJECT_DIR/.local-data"
LOCAL_PORT="${KIRO_GATEWAY_PORT:-18080}"

compose() {
  if [ -f "$PROJECT_DIR/.env.local" ]; then
    LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" KIRO_GATEWAY_PORT="$LOCAL_PORT" \
      docker compose --env-file "$PROJECT_DIR/.env.local" \
        -f "$PROJECT_DIR/compose.local.yml" "$@"
  else
    LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)" KIRO_GATEWAY_PORT="$LOCAL_PORT" \
      docker compose -f "$PROJECT_DIR/compose.local.yml" "$@"
  fi
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

prepare_directories() {
  mkdir -p "$DATA_DIR/tunnel"
  chmod 700 "$DATA_DIR" "$DATA_DIR/tunnel"
}

start() {
  require_command docker
  prepare_directories
  compose up -d --build
  echo "Local console: http://127.0.0.1:$LOCAL_PORT/setup"
  echo "Public endpoint activates after Cloudflare and Kiro authorization."
}

stop() {
  require_command docker
  compose down
}

restart() {
  require_command docker
  compose restart
}

status() {
  require_command docker
  compose ps
}

logs() {
  require_command docker
  compose logs -f --tail=200
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) restart ;;
  status) status ;;
  logs) logs ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs}" >&2
    exit 2
    ;;
esac
