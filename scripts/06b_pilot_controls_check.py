"""Verify signal-to-noise, Trametinib 2-plate replicate ceiling, pairwise
orthogonality, and CellGemma Mean Shift Baseline across all five A549 5.0 uM
controls (Retinoic acid, Resveratrol, Panobinostat, Trametinib, Bortezomib).

Gene universe: CellGemma's 19,720 Tahoe genes intersected with baseMean >= 10.
Usage:
  python -I scripts/06b_pilot_controls_check.py out/ground_truth data/cellgemma_assets/mean_delta_global.json
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

gt_dir = Path(sys.argv[1])
md_path = Path(sys.argv[2])

raw_md = json.loads(md_path.read_text(encoding="utf-8"))
mean_delta = {k.upper(): float(v) for k, v in raw_md.items()}
dec_genes = set(mean_delta)


def load(fname):
    d = {}
    with open(gt_dir / fname, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                padj = float(r["padj"]) if r.get("padj") not in (None, "", "None") else float("nan")
                d[r["gene_name"].upper()] = (float(r["log2FoldChange"]), float(r["baseMean"]), padj)
            except (TypeError, ValueError):
                pass
    return d


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def corr(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


slices = {
    "RetinoicAcid_p6": load("gt_Retinoicacid_A549_5_p6.csv"),
    "RetinoicAcid_p14": load("gt_Retinoicacid_A549_5_p14.csv"),
    "Resveratrol_p6": load("gt_Resveratrol_A549_5_p6.csv"),
    "Resveratrol_p14": load("gt_Resveratrol_A549_5_p14.csv"),
    "Panobinostat_p12": load("gt_Panobinostat_A549_5_p12.csv"),
    "Trametinib_p12": load("gt_Trametinib_A549_5_p12.csv"),
    "Trametinib_p3": load("gt_Trametinib_A549_5_p3.csv"),
    "Bortezomib_p3": load("gt_Bortezomib_A549_5_p3.csv"),
}

# 1. Trametinib replicate ceiling (p12 vs p3)
g_tram = sorted(
    g for g in (set(slices["Trametinib_p12"]) & set(slices["Trametinib_p3"]) & dec_genes)
    if slices["Trametinib_p12"][g][1] >= 10 and slices["Trametinib_p3"][g][1] >= 10
)
pr_t, sp_t = corr(
    [slices["Trametinib_p12"][g][0] for g in g_tram],
    [slices["Trametinib_p3"][g][0] for g in g_tram],
)
print(f"=== Trametinib A549 5.0 uM replicate ceiling (p12 vs p3, n={len(g_tram)}) ===")
print(f"  A = {pr_t:.3f} (Spearman {sp_t:.3f})  ->  ceiling_1p = {math.sqrt(max(0, pr_t)):.3f}, ceiling_2p = {math.sqrt(max(0, 2*pr_t/(1+pr_t))):.3f}")

# 2. Signal strength & Mean Shift Baseline per drug
print("\n=== Signal strength & CellGemma Mean Shift Baseline (decoder_19720 & baseMean>=10) ===")
print(f"{'slice':18s} {'n':>6s} {'std(LFC)':>9s} {'DE(padj<.05,|LFC|>.5)':>22s} {'ms_r':>7s} {'ms_rho':>7s}")
for k, d in slices.items():
    g = sorted(x for x in (set(d) & dec_genes) if d[x][1] >= 10)
    lfc = np.array([d[x][0] for x in g])
    ms = np.array([mean_delta[x] for x in g])
    n_de = sum(1 for x in g if not math.isnan(d[x][2]) and d[x][2] < 0.05 and abs(d[x][0]) > 0.5)
    pr, sp = corr(ms, lfc)
    print(f"{k:18s} {len(g):6d} {np.std(lfc):9.3f} {n_de:22d} {pr:7.3f} {sp:7.3f}")

# 3. Cross-drug orthogonality (using 2-plate avg for RA, Resv, Tram; single plate for Pano, Bort)
drugs = {}
for name, keys in [
    ("RA", ["RetinoicAcid_p6", "RetinoicAcid_p14"]),
    ("Resv", ["Resveratrol_p6", "Resveratrol_p14"]),
    ("Pano", ["Panobinostat_p12"]),
    ("Tram", ["Trametinib_p12", "Trametinib_p3"]),
    ("Bort", ["Bortezomib_p3"]),
]:
    common = set.intersection(*(set(slices[k]) for k in keys)) & dec_genes
    drugs[name] = {
        g: float(np.mean([slices[k][g][0] for k in keys]))
        for g in common
        if all(slices[k][g][1] >= 10 for k in keys)
    }

names = list(drugs.keys())
print("\n=== Pairwise Pearson r across the 5 A549 5.0 uM controls (decoder_19720 & baseMean>=10) ===")
print("        " + " ".join(f"{n:>7s}" for n in names))
for a in names:
    row = []
    for b in names:
        g = sorted(set(drugs[a]) & set(drugs[b]))
        pr, _ = corr([drugs[a][x] for x in g], [drugs[b][x] for x in g])
        row.append(f"{pr:7.3f}")
    print(f"{a:6s}  " + " ".join(row))
