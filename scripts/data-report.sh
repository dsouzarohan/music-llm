#!/usr/bin/env bash
# Writes a data report over the GigaMIDI manifest: <out>.md and <out>.json.
# Extra arguments go to src/data_prep/report.py, e.g.
#   scripts/data-report.sh --out docs/data/report-v0
#   scripts/data-report.sh --out /tmp/report --sample 500
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.data_prep.report "$@"
