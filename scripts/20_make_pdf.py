"""20_make_pdf.py - Render TECHNICAL_PAPER.md to a print-styled HTML, then to PDF via Word.

Usage: ./.venv/Scripts/python.exe -I scripts/20_make_pdf.py
Writes: build/technical-report.html  and  technical-report.pdf
"""
import os
import re

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
os.makedirs(BUILD, exist_ok=True)

md = open(os.path.join(ROOT, "TECHNICAL_PAPER.md"), encoding="utf8").read()

# Point image refs at absolute paths so Word resolves them.
md = re.sub(r"!\[([^\]]*)\]\(figures/([^)]+)\)",
            lambda m: '![%s](file:///%s)' % (
                m.group(1),
                os.path.join(ROOT, "figures", m.group(2)).replace("\\", "/")),
            md)

body = markdown.markdown(md, extensions=["tables", "sane_lists"])

# Word sizes images from their native pixel dimensions and ignores CSS percentages,
# so pin an explicit width that fits the 6.8in text column (640px @ 96dpi = 6.67in).
body = body.replace("<img ", '<img width="640" ')

CSS = """
@page { size: Letter; margin: 0.9in 0.85in; }
body { font-family: "Georgia","Times New Roman",serif; font-size: 10.5pt; line-height: 1.45;
       color: #15223B; }
h1 { font-family: "Arial",sans-serif; font-size: 19pt; line-height: 1.18; margin: 0 0 4pt;
     color: #15223B; }
h2 { font-family: "Arial",sans-serif; font-size: 13pt; margin: 20pt 0 5pt; color: #15223B;
     border-bottom: 1px solid #C9CDD6; padding-bottom: 3pt; }
h3 { font-family: "Arial",sans-serif; font-size: 11pt; margin: 14pt 0 4pt; color: #1D4A86; }
p, li { margin: 0 0 7pt; }
strong { color: #15223B; }
code { font-family: "Consolas","Courier New",monospace; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; margin: 7pt 0 10pt; font-size: 9pt; }
th { font-family: "Arial",sans-serif; font-size: 8pt; text-transform: uppercase;
     letter-spacing: 0.03em; color: #5B6272; text-align: left;
     border-bottom: 1.2pt solid #15223B; padding: 4pt 5pt; }
td { padding: 3.5pt 5pt; border-bottom: 0.5pt solid #C9CDD6; vertical-align: top; }
img { width: 100%; margin: 8pt 0; }
hr { border: none; border-top: 0.75pt solid #C9CDD6; margin: 16pt 0; }
em { color: #5B6272; }
"""

html = ("<!doctype html><html><head><meta charset='utf-8'>"
        "<title>A Structure-Sensitive but Pathway-Blind Virtual Cell</title>"
        "<style>%s</style></head><body>%s</body></html>" % (CSS, body))

hpath = os.path.join(BUILD, "technical-report.html")
open(hpath, "w", encoding="utf8", newline="").write(html)
print("wrote", hpath, len(html), "bytes")
