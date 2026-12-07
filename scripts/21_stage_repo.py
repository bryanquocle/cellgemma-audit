"""21_stage_repo.py - Stage the public GitHub repo for the CellGemma audit.

Copies code, docs, figures and all non-raw results into ../cellgemma-audit-github/.
Ground-truth CSVs are gzipped (31 MB -> ~7 MB). The 572 raw generations and the
third-party Tahoe/GEO downloads are NOT included; those go to Zenodo.

Usage: ./.venv/Scripts/python.exe -I scripts/21_stage_repo.py
"""
import gzip
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(os.path.dirname(ROOT), "cellgemma-audit-github")

KEEP = {".git"}


def _clear(path, tries=5):
    """Empty the staging dir but NEVER touch .git - the repo lives there.

    OneDrive intermittently holds directory handles, so retry before giving up.
    """
    import time
    for entry in os.listdir(path):
        if entry in KEEP:
            continue
        target = os.path.join(path, entry)
        for _ in range(tries):
            try:
                if os.path.isdir(target):
                    shutil.rmtree(target)
                else:
                    os.remove(target)
                break
            except PermissionError:
                time.sleep(1.5)


if os.path.isdir(DEST):
    _clear(DEST)
os.makedirs(DEST, exist_ok=True)

DOCS = ["README.md", "TECHNICAL_PAPER.md", "WHITEPAPER.md", "PREREGISTRATION.md",
        "RESULTS.md", "SESSION_NOTES.md", "REVIEW_REQUEST.md", "requirements.lock",
        "technical-report.pdf",
        # repo metadata - these live in the source project so re-staging keeps them
        "LICENSE", "LICENSE-DATA.md", "CITATION.cff", ".gitignore"]

n_files = 0
total = 0


def put(src, rel):
    global n_files, total
    dst = os.path.join(DEST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    n_files += 1
    total += os.path.getsize(dst)


for d in DOCS:
    p = os.path.join(ROOT, d)
    if os.path.exists(p):
        put(p, d)

for f in sorted(os.listdir(os.path.join(ROOT, "scripts"))):
    if f.endswith(".py"):
        put(os.path.join(ROOT, "scripts", f), "scripts/" + f)

for f in sorted(os.listdir(os.path.join(ROOT, "figures"))):
    put(os.path.join(ROOT, "figures", f), "figures/" + f)

# Results: everything under out/ except the raw generations.
for r, dirs, files in os.walk(os.path.join(ROOT, "out")):
    dirs[:] = [d for d in dirs if d != "raw"]
    for f in files:
        src = os.path.join(r, f)
        rel = os.path.relpath(src, ROOT).replace("\\", "/")
        if "/ground_truth/" in rel and f.endswith(".csv"):
            # gzip the big DESeq2 tables
            dst = os.path.join(DEST, rel + ".gz")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            # mtime=0 keeps the output byte-identical between runs, so
            # re-staging does not show every archive as modified in git.
            with open(src, "rb") as fi, open(dst, "wb") as raw:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                   compresslevel=9, mtime=0) as fo:
                    shutil.copyfileobj(fi, fo)
            n_files += 1
            total += os.path.getsize(dst)
        else:
            put(src, rel)

print("staged %d files, %.1f MB -> %s" % (n_files, total / 1e6, DEST))
