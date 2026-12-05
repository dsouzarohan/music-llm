#!/usr/bin/env bash
# Creates .venv from pyproject.toml + uv.lock, including the dev group, on a uv-managed Python
# (it ships Python.h, which torch.compile's Triton build needs; some system Pythons lack it).
set -euo pipefail
cd "$(dirname "$0")/.."

UV_PYTHON_PREFERENCE=only-managed uv sync --locked "$@"
