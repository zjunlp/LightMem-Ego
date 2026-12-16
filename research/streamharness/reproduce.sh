#!/usr/bin/env bash
set -euo pipefail

python -m pytest ../../../StreamHarness/tests -q
python ../../../StreamHarness/examples/standalone_replay.py
