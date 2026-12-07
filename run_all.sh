#!/usr/bin/env bash
# run the whole project on mac / linux / git bash:  bash run_all.sh
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

echo "installing requirements..."
pip install -q -r requirements.txt

python src/run_all.py
echo "done. charts are in images/, results in results/"
