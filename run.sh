#!/bin/bash
cd "$(dirname "$0")/src"
export CACTUS_TELEMETRY=0
export HF_HUB_OFFLINE=1          # Mirage weights are cached in ~/.cache/huggingface: no internet needed (venue)
export HF_HUB_DISABLE_TELEMETRY=1
exec ../venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port "${PORT:-8000}" --timeout-graceful-shutdown 2
