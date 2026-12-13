#!/bin/bash
set -e
cd "$(dirname "$0")"
if [ ! -x venv/bin/pip ]; then
  rm -rf venv
  if ! python3 -m venv venv 2>/dev/null; then
    rm -rf venv
    python3 -m venv --without-pip venv
    curl -sSL https://bootstrap.pypa.io/get-pip.py | venv/bin/python
  fi
fi
venv/bin/pip install -r requirements.txt
./download_models.sh
echo "Done. Start the dashboard with ./run.sh"
