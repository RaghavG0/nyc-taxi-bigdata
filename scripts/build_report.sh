#!/usr/bin/env bash
# Kept for compatibility: builds the report via scripts/build_report.py.
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-python}" scripts/build_report.py
