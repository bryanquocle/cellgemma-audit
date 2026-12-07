"""Pull measured Tahoe A549 DESeq2 ground truth (5.0 uM) for the three high-SNR
aromatic in-training controls added in Amendment 3:
  - Panobinostat (HDAC inhibitor)
  - Trametinib   (MEK1/2 inhibitor)
  - Bortezomib   (Proteasome inhibitor)

Uses the same anonymous Hugging Face datasets-server /filter endpoint and page
cache as scripts/05_pull_ground_truth.py.

Usage:
  Probe available plates/counts first:
    python -I scripts/05b_pull_pilot_controls.py --probe
  Pull all discovered A549 5.0 uM slices (supports --worker=i/n):
    python -I scripts/05b_pull_pilot_controls.py data/raw out/ground_truth [--worker=0/3]
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import random
import sys
import time

if sys.platform == "win32":
    _conda_dll = os.path.join(sys.base_prefix, "Library", "bin")
    if os.path.isdir(_conda_dll):
        os.add_dll_directory(_conda_dll)
        os.environ["PATH"] = _conda_dll + os.pathsep + os.environ.get("PATH", "")

import requests

API = "https://datasets-server.huggingface.co/filter"
BASE = {
    "dataset": "tahoebio/Tahoe-100M",
    "config": "pseudobulk_differential_expression",
    "split": "train",
}
PAGE = 100
UA = "research-script"
DRUGS = ["Panobinostat", "Trametinib", "Bortezomib"]
CELL = "A549"
CONC = 5.0
KEEP = ["gene_name", "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj"]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    return s


def fetch(where: str, offset: int, limit: int = PAGE, session: requests.Session | None = None) -> dict:
    sess = session or make_session()
    q = dict(BASE, where=where, limit=limit, offset=offset)
    for attempt in range(8):
        try:
            r = sess.get(API, params=q, timeout=90)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = 5 * 2 ** attempt + random.random() * 3
                print(f"    HTTP {r.status_code} at offset {offset}, retry in {wait:.0f}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            wait = 5 * 2 ** attempt + random.random() * 3
            print(f"    {type(e).__name__}: {e} at offset {offset}, retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"gave up at offset {offset}: {where}")


def discover_plates(drug: str, cell: str = CELL, conc: float = CONC) -> list[tuple[str, int]]:
    """Find which plates exist in the indexed slice for (drug, cell, conc) by probing GAPDH."""
    where_g = (
        f"\"drug\"='{drug}' AND \"Cell_Name_Vevo\"='{cell}' AND "
        f"\"concentration\"={conc} AND \"gene_name\"='GAPDH'"
    )
    d = fetch(where_g, 0, limit=50)
    plates = sorted({str(r["row"]["plate"]) for r in d.get("rows", []) if r["row"].get("plate") is not None})
    found = []
    for p in plates:
        where_p = (
            f"\"drug\"='{drug}' AND \"Cell_Name_Vevo\"='{cell}' AND "
            f"\"concentration\"={conc} AND \"plate\"='{p}' AND \"log2FoldChange\" IS NOT NULL"
        )
        dp = fetch(where_p, 0, limit=1)
        found.append((p, int(dp.get("num_rows_total", 0))))
        time.sleep(0.3)
    return found


def tag(drug: str, cell: str, conc: float, plate: str) -> str:
    return f"{drug.replace(' ', '')}_{cell.replace(' ', '')}_{conc:g}_p{plate}"


def pull_slice(drug: str, cell: str, conc: float, plate: str, raw_dir: str, out_dir: str) -> str:
    t = tag(drug, cell, conc, plate)
    out_csv = os.path.join(out_dir, f"gt_{t}.csv")
    if os.path.exists(out_csv):
        print(f"[skip] {t} already written", flush=True)
        return out_csv
    where = (
        f"\"drug\"='{drug}' AND \"Cell_Name_Vevo\"='{cell}' AND "
        f"\"concentration\"={conc} AND \"plate\"='{plate}' AND "
        f"\"log2FoldChange\" IS NOT NULL"
    )
    cache = os.path.join(raw_dir, t)
    os.makedirs(cache, exist_ok=True)

    sess = make_session()
    first = os.path.join(cache, "000000.json")
    if os.path.exists(first):
        d0 = json.load(open(first, encoding="utf-8"))
    else:
        d0 = fetch(where, 0, session=sess)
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
            d = fetch(where, p * PAGE, session=sess)
            json.dump(d, open(f, "w", encoding="utf-8"))
            time.sleep(0.4 + random.random() * 0.4)
        rows += [r["row"] for r in d.get("rows", [])]
        if p and p % 50 == 0:
            print(f"    [{t}] page {p}/{pages}", flush=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(KEEP)
        for r in sorted(rows, key=lambda r: r["gene_name"]):
            w.writerow([r[k] for k in KEEP])
    print(f"  wrote {out_csv} ({len(rows):,} rows)", flush=True)
    return out_csv


def main():
    if "--probe" in sys.argv:
        for drug in DRUGS:
            for conc in (5.0, 0.5):
                res = discover_plates(drug, CELL, conc)
                print(f"{drug:14s} {CELL} {conc:g} uM -> plates: {res}", flush=True)
        return

    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw_dir, out_dir = pos[0], pos[1]
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    slices = []
    for drug in DRUGS:
        found = discover_plates(drug, CELL, CONC)
        for plate, n_rows in found:
            if n_rows > 0:
                slices.append((drug, CELL, CONC, plate))

    workers = 1
    for a in sys.argv:
        if a.startswith("--worker="):
            i, n = map(int, a.split("=", 1)[1].split("/"))
            slices = slices[i::n]
        elif a.startswith("--parallel="):
            workers = max(1, int(a.split("=", 1)[1]))

    print(f"Pulling {len(slices)} slices with {workers} parallel worker(s): {slices}", flush=True)

    if workers == 1:
        for drug, cell, conc, plate in slices:
            pull_slice(drug, cell, conc, plate, raw_dir, out_dir)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(pull_slice, d, c, conc, p, raw_dir, out_dir) for d, c, conc, p in slices]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
