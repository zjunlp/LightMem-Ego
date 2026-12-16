#!/usr/bin/env bash
set -euo pipefail

python -m pytest ../../../LightHarness/tests -q
python ../../../LightHarness/examples/standalone_replay.py
