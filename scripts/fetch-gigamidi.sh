#!/usr/bin/env bash
# Downloads GigaMIDI v2.0.0 (pinned revision) to data/raw/gigamidi/ and verifies it against the Hub.
# Rerun to resume an interrupted download. Needs `uv run hf auth login` once per machine (gated repo).
# Extra arguments go to src/data_prep/fetch.py, e.g.
#   scripts/fetch-gigamidi.sh --list
#   scripts/fetch-gigamidi.sh --include 'v2.0.0/validation/00000.parquet'
#   scripts/fetch-gigamidi.sh --verify-only --sha256
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.data_prep.fetch "$@"
