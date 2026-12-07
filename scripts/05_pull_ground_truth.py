"""Stage 2 prep: pull measured Tahoe DESeq2 output for the two in-training
controls (resveratrol, retinoic acid) and compute the plate-to-plate noise
ceiling, before any model inference.

Source: the Hugging Face datasets-server /filter endpoint (anonymous). It only
indexes part of the table (`partial: True`): per drug it returns 8 slices =
A549 + COLO 205 x {0.05, 0.5, 5.0 uM}, with 5.0 uM measured twice (plates 6, 14).
Each slice is a complete 62,710-gene DESeq2 result.

Only non-null log2FoldChange rows are pulled. Every page is cached to disk, so
the run is resumable and never re-requests a page it already has.

Usage: python -I scripts/05_pull_ground_truth.py <raw_cache_dir> <out_dir>
Writes <out_dir>/gt_<drug>_<cell>_<conc>_p<plate>.csv  (gene_name, baseMean,
log2FoldChange, lfcSE, pvalue, padj)
"""
import csv
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

raw_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(raw_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

API = "https://datasets-server.huggingface.co/filter"
BASE = {"dataset": "tahoebio/Tahoe-100M",
        "config": "pseudobulk_differential_expression", "split": "train"}
PAGE = 100
UA = "research-script"

# The two-plate conditions (needed for the ceiling) plus the single-plate
# doses (needed later for Stage 2 grading and Stage 5 dose sensitivity).
SLICES = []
for drug in ["Resveratrol", "Retinoic acid"]:
    for cell in ["A549", "COLO 205"]:
        SLICES += [(drug, cell, 5.0, "6"), (drug, cell, 5.0, "14")]
        if "--all-doses" in sys.argv:
            SLICES += [(drug, cell, 0.05, "4"), (drug, cell, 0.5, "5")]

# --worker i/n : take every n-th slice starting at i, so n processes can share
# the job without touching the same slice (the page cache makes reruns safe).
for a in sys.argv:
    if a.startswith("--worker="):
        i, n = map(int, a.split("=", 1)[1].split("/"))
        SLICES = SLICES[i::n]

KEEP = ["gene_name", "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj"]


def fetch(where, offset):
    q = dict(BASE, where=where, limit=PAGE, offset=offset)
    url = API + "?" + urllib.parse.urlencode(q)
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            wait = (5 * 2 ** attempt if e.code in (429, 500, 502, 503, 504) else 5) + random.random() * 3
            print(f"    HTTP {e.code} at offset {offset}, retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            wait = 5 * 2 ** attempt + random.random() * 3
            print(f"    {type(e).__name__} at offset {offset}, retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"gave up at offset {offset}: {where}")


def tag(drug, cell, conc, plate):
    return f"{drug.replace(' ', '')}_{cell.replace(' ', '')}_{conc:g}_p{plate}"


for drug, cell, conc, plate in SLICES:
    t = tag(drug, cell, conc, plate)
    out_csv = os.path.join(out_dir, f"gt_{t}.csv")
    if os.path.exists(out_csv):
        print(f"[skip] {t} already written", flush=True)
        continue
    where = (f"\"drug\"='{drug}' AND \"Cell_Name_Vevo\"='{cell}' AND "
             f"\"concentration\"={conc} AND \"plate\"='{plate}' AND "
             f"\"log2FoldChange\" IS NOT NULL")
    cache = os.path.join(raw_dir, t)
    os.makedirs(cache, exist_ok=True)

    first = os.path.join(cache, "000000.json")
    if os.path.exists(first):
        d0 = json.load(open(first, encoding="utf-8"))
    else:
        d0 = fetch(where, 0)
        json.dump(d0, open(first, "w", encoding="utf-8"))
        time.sleep(0.4 + random.random() * 0.4)
    total = d0.get("num_rows_total", 0)
    pages = (total + PAGE - 1) // PAGE
    print(f"[{t}] {total:,} non-null rows -> {pages} pages", flush=True)

    rows = []
    for p in range(pages):
        f = os.path.join(cache, f"{p * PAGE:06d}.json")
        if os.path.exists(f):
            d = json.load(open(f, encoding="utf-8"))
        else:
            d = fetch(where, p * PAGE)
            json.dump(d, open(f, "w", encoding="utf-8"))
            time.sleep(0.4 + random.random() * 0.4)
        rows += [r["row"] for r in d.get("rows", [])]
        if p and p % 50 == 0:
            print(f"    page {p}/{pages}", flush=True)

    genes = {r["gene_name"] for r in rows}
    if len(rows) != total or len(genes) != total:
        print(f"  WARNING {t}: got {len(rows)} rows, {len(genes)} unique genes, expected {total}", flush=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(KEEP)
        for r in sorted(rows, key=lambda r: r["gene_name"]):
            w.writerow([r[k] for k in KEEP])
    print(f"  wrote {out_csv} ({len(rows):,} rows)", flush=True)

print("DONE", flush=True)
