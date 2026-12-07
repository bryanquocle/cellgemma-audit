"""22_zenodo_archive.py - Build the Zenodo deposit archive.

The GitHub repo carries code, docs and scored summaries (~16 MB). Zenodo gets all
of that PLUS the 572 raw generations, which are the primary artifact of the study
and too bulky for git.

Third-party downloads (data/raw Tahoe shards, data/geo count matrices) are NOT
included: they are redistributable but large and obtainable from their sources.

Usage: ./.venv/Scripts/python.exe -I scripts/22_zenodo_archive.py
Writes: dist/cellgemma-audit-v1.0.0.zip
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(os.path.dirname(ROOT), "cellgemma-audit-github")
DIST = os.path.join(ROOT, "dist")
os.makedirs(DIST, exist_ok=True)
OUT = os.path.join(DIST, "cellgemma-audit-v1.0.0.zip")

TOP = "cellgemma-audit-v1.0.0"
n = 0

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    # 1. everything in the staged public repo
    for r, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
        for f in files:
            src = os.path.join(r, f)
            z.write(src, TOP + "/" + os.path.relpath(src, REPO).replace("\\", "/"))
            n += 1
    # 2. the raw generations, which the repo omits
    for sweep in ("pilot", "phase3", "mcf7", "panel70"):
        raw = os.path.join(ROOT, "out", sweep, "raw")
        if not os.path.isdir(raw):
            continue
        for f in sorted(os.listdir(raw)):
            src = os.path.join(raw, f)
            z.write(src, "%s/out/%s/raw/%s" % (TOP, sweep, f))
            n += 1

print("wrote %s" % OUT)
print("%d files, %.1f MB" % (n, os.path.getsize(OUT) / 1e6))
