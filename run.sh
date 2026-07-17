#!/usr/bin/env bash
# Launch the developer-assistant REPL.
set -e
cd "$(dirname "$0")"
exec python3 assistant.py "$@"
