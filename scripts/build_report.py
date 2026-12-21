"""Build the extended report (docs/report) as HTML, PDF and DOCX.

    python scripts/build_report.py

Needs pandoc. The PDF is printed from the HTML by headless Chrome/Chromium
(set CHROME=/path/to/chrome if it is not on PATH); without a browser it falls
back to LibreOffice converting the DOCX. Appendix D (every SQL query) is
generated from sql/*.sql so it never goes stale. Run
scripts/make_figures.py, scripts/summarise_benchmark.py and
scripts/plot_bigquery_results.py first if the figures are missing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/report"
NAME = "NYC_Taxi_Analytics_Report_BigData"
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def sql_appendix() -> str:
    parts = ["\n# Appendix D. SQL queries\n",
             "All queries take the table and date range as parameters (`${TRIPS}`, "
             "`${START_DATE}`, `${END_DATE}`); `nyctaxi.bigquery.queries` substitutes them.\n"]
    for f in sorted((ROOT / "sql").glob("*.sql")):
        parts.append(f"\n## {f.name}\n\n```sql\n{f.read_text().rstrip()}\n```\n")
    return "\n".join(parts)


def find_chrome() -> str | None:
    for c in (os.environ.get("CHROME"), "google-chrome", "chromium", "chromium-browser", MAC_CHROME):
        if c and (shutil.which(c) or Path(c).exists()):
            return shutil.which(c) or c
    return None


def main() -> None:
    src = (REPORT / f"{NAME}.md").read_text() + sql_appendix()
    with tempfile.TemporaryDirectory() as tmp:
        md = Path(tmp) / f"{NAME}.md"
        md.write_text(src)
        common = ["pandoc", str(md), f"--resource-path={REPORT}", "--from=markdown"]
        html = REPORT / f"{NAME}.html"
        subprocess.run(common + ["--standalone", "--embed-resources", f"--css={REPORT / 'report.css'}",
                                 "--toc", "--toc-depth=1", "--metadata=toc-title:Contents",
                                 "-o", str(html)], check=True)
        docx = REPORT / f"{NAME}.docx"
        subprocess.run(common + ["--toc", "--toc-depth=1", "-o", str(docx)], check=True)
    pdf = REPORT / f"{NAME}.pdf"
    chrome = find_chrome()
    if chrome:
        subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", str(docx), "--outdir", str(REPORT)],
                       check=True, stdout=subprocess.DEVNULL)
    print(f"built {html.relative_to(ROOT)}, {docx.relative_to(ROOT)}, {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
