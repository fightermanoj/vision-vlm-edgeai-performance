#!/bin/bash
cd "$(dirname "$0")/src"
export CACTUS_TELEMETRY=0
exec ../venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port "${PORT:-8000}" --timeout-graceful-shutdown 2
