#!/usr/bin/env python3
"""Convert dual_memory_pipeline.md → PDF with weasyprint."""

import sys
from pathlib import Path

import markdown
import weasyprint

CSS = """
@page {
    size: A3 landscape;
    margin: 1.5cm;
}
body {
    font-family: "Noto Sans", "Helvetica Neue", Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.5;
    color: #1a1a1a;
    max-width: 100%;
}
h1 {
    font-size: 22pt;
    border-bottom: 2px solid #333;
    padding-bottom: 6px;
    margin-top: 0;
}
h2 {
    font-size: 15pt;
    color: #2c3e50;
    border-bottom: 1px solid #bbb;
    padding-bottom: 4px;
    margin-top: 28px;
    page-break-after: avoid;
}
pre {
    background: #f6f8fa;
    border: 1px solid #d1d5da;
    border-radius: 4px;
    padding: 12px 14px;
    font-family: "Courier New", "Liberation Mono", monospace;
    font-size: 8.5pt;
    line-height: 1.35;
    overflow-x: visible;
    white-space: pre;
    page-break-inside: avoid;
}
code {
    font-family: "Courier New", "Liberation Mono", monospace;
    font-size: 9pt;
    background: #f0f0f0;
    padding: 1px 4px;
    border-radius: 3px;
}
pre code {
    background: none;
    padding: 0;
    font-size: inherit;
}
table {
    border-collapse: collapse;
    width: 100%;
    margin: 12px 0;
    font-size: 10pt;
    page-break-inside: avoid;
}
th, td {
    border: 1px solid #c0c0c0;
    padding: 6px 10px;
    text-align: left;
}
th {
    background: #f0f3f5;
    font-weight: 600;
}
tr:nth-child(even) {
    background: #fafafa;
}
hr {
    border: none;
    border-top: 1px solid #ddd;
    margin: 20px 0;
}
strong {
    color: #1a1a2e;
}
p {
    margin: 6px 0;
}
"""


def main():
    md_path = Path(__file__).parent / "dual_memory_pipeline.md"
    out_path = md_path.with_suffix(".pdf")

    md_text = md_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code"],
    )
    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"></head>
<body>{html_body}</body></html>"""

    doc = weasyprint.HTML(string=full_html)
    doc.write_pdf(str(out_path), stylesheets=[weasyprint.CSS(string=CSS)])
    print(f"PDF saved → {out_path}")


if __name__ == "__main__":
    main()
