"""Stage 2b: find which of the 1026 pseudobulk-DE parquet files hold our
compounds. The files are sorted by drug name, so binary search on each file's
footer min/max is enough -- no full scan, no 429 storm.

Usage: python scripts/04_locate_drug_files.py <raw_dir> <out_dir>
Writes out/de_file_map.json
"""
import json
import os
import random
import sys
import time

import duckdb

raw, out = sys.argv[1], sys.argv[2]
idx = json.load(open(os.path.join(raw, "parquet_index.json"), encoding="utf-8"))
files = idx["pseudobulk_differential_expression"]["train"]
print(f"{len(files)} parquet files to search")

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET enable_progress_bar=false;")
con.execute("SET http_retries=8;")
con.execute("SET http_retry_wait_ms=3000;")
con.execute("SET http_retry_backoff=2;")
con.execute("SET http_timeout=120000;")

TARGETS = ["Resveratrol", "Retinoic acid"]

cache = {}
probes = {"n": 0}


def bounds(i):
    """(min_drug, max_drug) for file i, from the parquet footer. Cached."""
    if i in cache:
        return cache[i]
    url = files[i]
    for attempt in range(6):
        try:
            r = con.execute(
                f"SELECT min(drug), max(drug) FROM read_parquet('{url}')"
            ).fetchone()
            cache[i] = r
            probes["n"] += 1
            print(f"  probe {probes['n']:3d}  file {i:4d}  [{str(r[0])[:28]:28s} .. {str(r[1])[:28]:28s}]")
            time.sleep(1.5 + random.random())
            return r
        except Exception as e:
            wait = 5 * (2 ** attempt) + random.random() * 3
            print(f"  file {i}: {type(e).__name__}, retry in {wait:.0f}s")
            time.sleep(wait)
    raise SystemExit(f"gave up probing file {i}")


def find_range(drug):
    """Lowest and highest file index whose [min,max] span could contain drug."""
    lo, hi = 0, len(files) - 1
    # binary search for the first file whose max >= drug
    first = None
    a, b = lo, hi
    while a <= b:
        m = (a + b) // 2
        mn, mx = bounds(m)
        if mx is None:
            a = m + 1
            continue
        if mx >= drug:
            first = m
            b = m - 1
        else:
            a = m + 1
    if first is None:
        return []
    # walk forward while min <= drug
    hits = []
    i = first
    while i < len(files):
        mn, mx = bounds(i)
        if mn is not None and mn > drug:
            break
        if mn is not None and mx is not None and mn <= drug <= mx:
            hits.append(i)
        i += 1
        if len(hits) > 8:
            break
    return hits


result = {}
for d in TARGETS:
    print(f"\n=== locating '{d}' ===")
    hits = find_range(d)
    print(f"  -> files: {hits}")
    result[d] = {"file_indices": hits, "urls": [files[i] for i in hits]}

os.makedirs(out, exist_ok=True)
path = os.path.join(out, "de_file_map.json")
json.dump({"n_files_total": len(files), "targets": result,
           "probes_used": probes["n"]}, open(path, "w", encoding="utf-8"), indent=1)
print(f"\nwrote {path}  (after {probes['n']} footer probes)")
