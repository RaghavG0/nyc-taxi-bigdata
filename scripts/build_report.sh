#!/usr/bin/env bash
# Render docs/report/NYC_Taxi_Analytics_Report_BigData.md to .docx and .pdf
# (needs pandoc and LibreOffice). Figures: python scripts/make_figures.py and
# python scripts/summarise_benchmark.py must have run first.
set -euo pipefail
cd "$(dirname "$0")/../docs/report"
SRC=NYC_Taxi_Analytics_Report_BigData
pandoc "$SRC.md" --resource-path=. -o "$SRC.docx"
soffice --headless --convert-to pdf "$SRC.docx" --outdir . >/dev/null
echo "built docs/report/$SRC.docx and .pdf"
