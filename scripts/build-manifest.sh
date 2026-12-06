#!/usr/bin/env bash
# Builds the per-track GigaMIDI manifest: data/raw/gigamidi/v2.0.0 -> data/manifest/gigamidi-v2.0.0/.
# Resumable: rerun after an interrupt and finished shards are skipped. Extra arguments go to
# src/data_prep/manifest.py, e.g.
#   scripts/build-manifest.sh --shards validation/00000 --limit 2000 --out data/manifest/poc
#   scripts/build-manifest.sh --workers 14
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m src.data_prep.manifest "$@"
