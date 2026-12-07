"""Noise ceiling for Stage 2, pre-specified in PREREGISTRATION.md Amendments 2 & 3.

A. Replicate ceiling      same drug, plate 6 vs plate 14
                          (model ceiling = sqrt(A) vs 1 plate, sqrt(2A/(1+A)) vs 2-plate mean)
B_same. Same-plate cross  resveratrol vs retinoic acid, same plate (plate + shared biology)
B_cross. Cross-plate      resveratrol p6 vs RA p14, and resveratrol p14 vs RA p6 (shared biology only)
                          (B_same - B_cross isolates pure shared-plate/control artifact)
C. Drug-specific signal   (resv - RA) on plate 6 vs (resv - RA) on plate 14
M. Mean Shift Baseline    CellGemma decoders/tahoe/mean_delta_global.json vs measured A549 DE

Gene sets:
- decoder_19720_baseMean>=10  (Amendment 3 primary: CellGemma's 19,720 Tahoe genes & baseMean >= 10)
- decoder_19720_all_nonnull   (CellGemma's 19,720 Tahoe genes, all non-null)
- primary_all_nonnull         (Amendment 2 original: all non-null Ensembl genes)
- secondary_baseMean>=10      (Amendment 2 original: all Ensembl genes with baseMean >= 10)

Usage:
  python -I scripts/06_noise_ceiling.py <ground_truth_dir> <out_dir> [<mean_delta_global.json>]
Writes <out_dir>/noise_ceiling.csv and <out_dir>/mean_shift_baseline.csv
"""
import csv
import json
import math
import os
import sys

import numpy as np

gt, out = sys.argv[1], sys.argv[2]
md_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join("data", "cellgemma_assets", "mean_delta_global.json")

DRUGS = {"Resveratrol": "Resveratrol", "RA": "Retinoicacid"}
CELLS = ["A549", "COLO205"]
MIN_BASEMEAN = 10.0

RAR_GENES = ["RARB", "CYP26A1", "CYP26B1", "HOXA1", "DHRS3", "RBP1", "STRA6"]
NRF2_GENES = ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11", "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1"]


def load(drug_tag, cell, plate):
    f = os.path.join(gt, f"gt_{drug_tag}_{cell}_5_p{plate}.csv")
    d = {}
    with open(f, encoding="utf-8") as fh:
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
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def ceiling_1p(a):
    return math.sqrt(a) if a > 0 else 0.0


def ceiling_2p(a):
    return math.sqrt(2.0 * a / (1.0 + a)) if a > 0 else 0.0


mean_delta = {}
decoder_genes = None
if os.path.exists(md_path):
    raw_md = json.load(open(md_path, encoding="utf-8"))
    mean_delta = {k.upper(): float(v) for k, v in raw_md.items()}
    decoder_genes = set(mean_delta.keys())
    print(f"Loaded CellGemma mean_delta_global.json ({len(decoder_genes):,} Tahoe genes)")
else:
    print(f"WARNING: {md_path} not found; skipping decoder_19720 gene sets and mean_shift baseline.")


def select_genes(slices, min_bm, restrict_decoder):
    common = set.intersection(*(set(s) for s in slices))
    if restrict_decoder and decoder_genes is not None:
        common = common & decoder_genes
    if min_bm is not None:
        common = {g for g in common if all(s[g][1] >= min_bm for s in slices)}
    return sorted(common)


S = {(dk, c, p): load(dt, c, p) for dk, dt in DRUGS.items() for c in CELLS for p in ("6", "14")}

GENE_SETS = []
if decoder_genes is not None:
    GENE_SETS += [
        ("decoder_19720_baseMean>=10", MIN_BASEMEAN, True),
        ("decoder_19720_all_nonnull", None, True),
    ]
GENE_SETS += [
    ("primary_all_nonnull", None, False),
    ("secondary_baseMean>=10", MIN_BASEMEAN, False),
]

rows = []
for gs_name, min_bm, use_dec in GENE_SETS:
    for c in CELLS:
        # A: replicate ceiling (same drug, p6 vs p14)
        for dk in DRUGS:
            s6, s14 = S[(dk, c, "6")], S[(dk, c, "14")]
            g = select_genes([s6, s14], min_bm, use_dec)
            pr, sp = corr([s6[x][0] for x in g], [s14[x][0] for x in g])
            rows.append(["A_replicate", c, f"{dk} p6 vs p14", gs_name, len(g), pr, sp])
        # B_same: different drugs, same plate
        for p in ("6", "14"):
            r_, a_ = S[("Resveratrol", c, p)], S[("RA", c, p)]
            g = select_genes([r_, a_], min_bm, use_dec)
            pr, sp = corr([r_[x][0] for x in g], [a_[x][0] for x in g])
            rows.append(["B_plate", c, f"Resv vs RA on plate {p}", gs_name, len(g), pr, sp])
        # B_cross: different drugs, different plates (shared biology without shared control noise)
        for p_r, p_a in (("6", "14"), ("14", "6")):
            r_, a_ = S[("Resveratrol", c, p_r)], S[("RA", c, p_a)]
            g = select_genes([r_, a_], min_bm, use_dec)
            pr, sp = corr([r_[x][0] for x in g], [a_[x][0] for x in g])
            rows.append(["B_cross", c, f"Resv p{p_r} vs RA p{p_a}", gs_name, len(g), pr, sp])
        # C: reproducible drug-specific signal
        sl = [S[("Resveratrol", c, "6")], S[("RA", c, "6")], S[("Resveratrol", c, "14")], S[("RA", c, "14")]]
        g = select_genes(sl, min_bm, use_dec)
        d6 = [sl[0][x][0] - sl[1][x][0] for x in g]
        d14 = [sl[2][x][0] - sl[3][x][0] for x in g]
        pr, sp = corr(d6, d14)
        rows.append(["C_drug_specific", c, "(Resv-RA) p6 vs p14", gs_name, len(g), pr, sp])

os.makedirs(out, exist_ok=True)
path = os.path.join(out, "noise_ceiling.csv")
with open(path, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["test", "cell_line", "comparison", "gene_set", "n_genes", "pearson", "spearman"])
    for r in rows:
        w.writerow(r[:5] + [f"{r[5]:.4f}", f"{r[6]:.4f}"])

for gs_name, _, _ in GENE_SETS:
    print(f"\n=== {gs_name} ===")
    print(f"{'test':16s} {'cell':8s} {'comparison':24s} {'n':>6s} {'pearson':>8s} {'spearman':>8s}")
    for r in rows:
        if r[3] == gs_name:
            print(f"{r[0]:16s} {r[1]:8s} {r[2]:24s} {r[4]:6d} {r[5]:8.3f} {r[6]:8.3f}")
    for scope_label, cell_filter in [("ALL (A549+COLO205)", None), ("A549 ONLY (CellGemma bundled)", "A549")]:
        sub = [r for r in rows if r[3] == gs_name and (cell_filter is None or r[1] == cell_filter)]
        A = float(np.mean([r[5] for r in sub if r[0] == "A_replicate"]))
        B = float(np.mean([r[5] for r in sub if r[0] == "B_plate"]))
        Bc = float(np.mean([r[5] for r in sub if r[0] == "B_cross"]))
        C = float(np.mean([r[5] for r in sub if r[0] == "C_drug_specific"]))
        print(f"  [{scope_label}]")
        print(f"    mean A (replicate r)       = {A:.3f}   -> ceiling_1p={ceiling_1p(A):.3f}, ceiling_2p={ceiling_2p(A):.3f}")
        print(f"    mean B_same (same-plate)   = {B:.3f}")
        print(f"    mean B_cross (cross-plate) = {Bc:.3f}   -> plate artifact (B_same - B_cross) = {B - Bc:+.3f}")
        print(f"    A - B_cross (drug signal)  = {A - Bc:+.3f}")
        print(f"    mean C (Resv-RA p6 vs p14) = {C:.3f}")
        print(f"    Am2 rules: B>=A: {'YES' if B >= A else 'no'} | A<=0.40: {'YES' if A <= 0.40 else 'no'} | C<=0.10: {'YES' if C <= 0.10 else 'no'}")
        print(f"    Am3 stop:  ceiling_1p<=0.40 (A<=0.16): {'YES' if A <= 0.16 else 'no'} | ceiling_2p<=0.40 (A<=0.09): {'YES' if A <= 0.09 else 'no'}")

# ---------- Mean Shift Baseline (Amendment 3) ----------
if mean_delta:
    ms_rows = []
    print("\n=== CellGemma Mean Shift Baseline (mean_delta_global.json) vs Measured Tahoe DE ===")
    print(f"{'cell':8s} {'drug':12s} {'target':10s} {'gene_set':28s} {'n':>6s} {'pearson':>8s} {'spearman':>8s}")
    for gs_name, min_bm in [("decoder_19720_baseMean>=10", MIN_BASEMEAN), ("decoder_19720_all_nonnull", None)]:
        for c in CELLS:
            for dk in DRUGS:
                s6, s14 = S[(dk, c, "6")], S[(dk, c, "14")]
                for p, sl in (("p6", [s6]), ("p14", [s14])):
                    g = select_genes(sl, min_bm, True)
                    pr, sp = corr([mean_delta[x] for x in g], [sl[0][x][0] for x in g])
                    ms_rows.append([c, dk, p, gs_name, len(g), pr, sp])
                    print(f"{c:8s} {dk:12s} {p:10s} {gs_name:28s} {len(g):6d} {pr:8.3f} {sp:8.3f}")
                g2 = select_genes([s6, s14], min_bm, True)
                avg_lfc = [0.5 * (s6[x][0] + s14[x][0]) for x in g2]
                pr, sp = corr([mean_delta[x] for x in g2], avg_lfc)
                ms_rows.append([c, dk, "2plate_avg", gs_name, len(g2), pr, sp])
                print(f"{c:8s} {dk:12s} {'2plate_avg':10s} {gs_name:28s} {len(g2):6d} {pr:8.3f} {sp:8.3f}")

    ms_path = os.path.join(out, "mean_shift_baseline.csv")
    with open(ms_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cell_line", "drug", "target", "gene_set", "n_genes", "pearson", "spearman"])
        for r in ms_rows:
            w.writerow(r[:5] + [f"{r[5]:.4f}", f"{r[6]:.4f}"])
    print(f"wrote {ms_path}")

# ---------- Pre-specified gene-set biological sanity check in A549 ground truth ----------
print("\n=== Pre-specified gene sets in measured A549 Tahoe DE (5.0 uM, p6 / p14) ===")
for label, dk, glist in [("RAR under Retinoic acid", "RA", RAR_GENES), ("NRF2 under Resveratrol", "Resveratrol", NRF2_GENES), ("NRF2 under Retinoic acid", "RA", NRF2_GENES)]:
    print(f"\n  {label}:")
    s6, s14 = S[(dk, "A549", "6")], S[(dk, "A549", "14")]
    for g in glist:
        v6 = s6.get(g)
        v14 = s14.get(g)
        t6 = f"LFC={v6[0]:+.3f} (bm={v6[1]:.1f}, padj={v6[2]:.2g})" if v6 else "missing"
        t14 = f"LFC={v14[0]:+.3f} (bm={v14[1]:.1f}, padj={v14[2]:.2g})" if v14 else "missing"
        print(f"    {g:8s}  p6: {t6:34s}  p14: {t14}")

print(f"\nwrote {path}")
