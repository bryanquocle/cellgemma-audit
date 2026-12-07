"""18_rescore_all.py - Clean-room rescore (Dec 7, 2026).

Independently regenerates every headline number in RESULTS.md / README.md
straight from the raw artefacts on disk:
  - out/ground_truth/*.csv      (Tahoe DESeq2 slices)
  - out/{pilot,phase3,mcf7,panel70}/raw/*.{json,npz}   (572 generations)

It does NOT import or re-run any earlier scoring script. Definitions are taken
from PREREGISTRATION.md (Amendments 2, 3, 4) and re-implemented here.

Usage:  ./.venv/Scripts/python.exe -I scripts/18_rescore_all.py
Writes: out/rescore/rescore_report.csv  and  out/rescore/protocol_audit.csv
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "rescore")
os.makedirs(OUT, exist_ok=True)

# Pre-specified batteries (PREREGISTRATION.md line 84 onward)
RAR_GENES = ["RARB", "CYP26A1", "CYP26B1", "HOXA1", "DHRS3", "RBP1", "STRA6"]
NRF2_GENES = ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11", "SRXN1",
              "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1"]
# FTL and FTH1 are constitutive ferritins rather than inducible detox markers.
# They stay in the primary battery because the pre-registration put them there;
# NRF2_INDUCIBLE is reported alongside as a pre-specified sensitivity analysis.
NRF2_INDUCIBLE = [g for g in NRF2_GENES if g not in ("FTL", "FTH1")]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]

rows = []          # rescore_report.csv
audit = []         # protocol_audit.csv


def rec(metric, published, observed, note=""):
    """Record one rescored number beside the value the study published."""
    try:
        delta = None if published is None else round(float(observed) - float(published), 4)
        match = "" if published is None else ("MATCH" if abs(delta) <= 0.005 else "DIFFERS")
    except (TypeError, ValueError):
        delta, match = None, ""
    rows.append(dict(metric=metric, published=published,
                     rescored=round(float(observed), 4), delta=delta,
                     verdict=match, note=note))


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    def rank(x):
        x = np.asarray(x, float)
        order = x.argsort()
        r = np.empty(len(x), float)
        r[order] = np.arange(len(x), dtype=float)
        # average ties
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, r)
        return (sums / cnt)[inv]
    return pearson(rank(a), rank(b))


# ---------------------------------------------------------------- ground truth
def load_gt(path):
    """gene_name -> log2FoldChange, keeping baseMean for filtering."""
    lfc, base = {}, {}
    with open(path, newline="", encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            g = r["gene_name"].upper()
            try:
                v = float(r["log2FoldChange"])
                bm = float(r["baseMean"])
            except (ValueError, KeyError):
                continue
            if np.isnan(v):
                continue
            lfc[g] = v
            base[g] = bm
    return lfc, base


def gt(name):
    return load_gt(os.path.join(ROOT, "out", "ground_truth", name))


def common(dicts, bases, decoder, min_base=10.0):
    """Decoder genes present in every slice with baseMean >= min_base in all."""
    keys = set(decoder)
    for d, b in zip(dicts, bases):
        keys &= {g for g in d if b.get(g, 0.0) >= min_base}
    return sorted(keys)


DECODER = json.load(open(os.path.join(ROOT, "out", "pilot", "tahoe_genes.json")))
if isinstance(DECODER, dict):
    DECODER = DECODER.get("genes", DECODER.get("tahoe", []))
DECODER = [g.upper() for g in DECODER]
DEC_INDEX = {g: i for i, g in enumerate(DECODER)}
print(f"decoder genes: {len(DECODER)}")

print("\n=== Phase 1: noise ceiling (A549, baseMean>=10) ===")
rv6, rb6 = gt("gt_Resveratrol_A549_5_p6.csv")
rv14, rb14 = gt("gt_Resveratrol_A549_5_p14.csv")
ra6, ab6 = gt("gt_Retinoicacid_A549_5_p6.csv")
ra14, ab14 = gt("gt_Retinoicacid_A549_5_p14.csv")


def corr_pair(d1, b1, d2, b2):
    g = common([d1, d2], [b1, b2], DECODER)
    return pearson([d1[x] for x in g], [d2[x] for x in g]), len(g)


a_resv, n1 = corr_pair(rv6, rb6, rv14, rb14)
a_ra, n2 = corr_pair(ra6, ab6, ra14, ab14)
A = (a_resv + a_ra) / 2
rec("Phase1 A_replicate Resv p6-p14", 0.3469, a_resv, f"n={n1}")
rec("Phase1 A_replicate RA p6-p14", 0.4229, a_ra, f"n={n2}")
rec("Phase1 A (mean replicate)", 0.385, A, "headline")

b6, _ = corr_pair(rv6, rb6, ra6, ab6)
b14, _ = corr_pair(rv14, rb14, ra14, ab14)
B_same = (b6 + b14) / 2
rec("Phase1 B_same (mean)", 0.442, B_same)

bx1, _ = corr_pair(rv6, rb6, ra14, ab14)
bx2, _ = corr_pair(rv14, rb14, ra6, ab6)
B_cross = (bx1 + bx2) / 2
rec("Phase1 B_cross (mean)", 0.342, B_cross)

# C: drug-specific reproducibility, (Resv - RA) on p6 vs on p14
g = common([rv6, ra6, rv14, ra14], [rb6, ab6, rb14, ab14], DECODER)
C = pearson([rv6[x] - ra6[x] for x in g], [rv14[x] - ra14[x] for x in g])
rec("Phase1 C drug-specific", 0.077, C, f"n={len(g)}")

# Amendment 3 attenuation ceilings
rec("Phase1 ceiling sqrt(A) single plate", 0.620, np.sqrt(A), "Amendment 3")
rec("Phase1 ceiling 2-plate mean", 0.746, np.sqrt(2 * A / (1 + A)), "Amendment 3")

# Trivial baseline: mean_delta_global vs measured A549 resveratrol 2-plate mean
mdg_path = os.path.join(ROOT, "data", "cellgemma_assets", "mean_delta_global.json")
mdg_raw = json.load(open(mdg_path))
if isinstance(mdg_raw, dict):
    mdg = {k: float(v) for k, v in mdg_raw.items()} if not isinstance(
        next(iter(mdg_raw.values())), (list, dict)) else None
    if mdg is None:
        vals = mdg_raw.get("mean_delta_global") or mdg_raw.get("values")
        mdg = {g: float(v) for g, v in zip(DECODER, vals)}
else:
    mdg = {g: float(v) for g, v in zip(DECODER, mdg_raw)}

g = common([rv6, rv14], [rb6, rb14], DECODER)
g = [x for x in g if x in mdg]
meas = [(rv6[x] + rv14[x]) / 2 for x in g]
r_mdg = pearson([mdg[x] for x in g], meas)
rec("Phase1 mean_delta_global vs Resv 2-plate", 0.366, r_mdg,
    f"trivial baseline, n={len(g)}")

# ------------------------------------------------------------------ model side
print("\n=== Protocol audit: every scored generation ===")
PREREG = {"temperature_stage2_4": 0.0, "temperature_stage3": 0.7,
          "max_new_tokens": 8192}

gens = defaultdict(list)   # condition_id -> list of (json, npz path)
tok_cap = temp_set = total = 0
ngene = []
for d in ["pilot", "phase3", "mcf7", "panel70"]:
    for jf in glob.glob(os.path.join(ROOT, "out", d, "raw", "*.json")):
        j = json.load(open(jf))
        npz = jf[:-5] + ".npz"
        if not os.path.exists(npz):
            continue
        total += 1
        # Key by (source dir, condition_id): 3 Unknown__SMI_* ids appear in BOTH
        # pilot (5 cells) and phase3 (20 stability draws on cell_idx 0). Pooling
        # them silently mixes two different experiments.
        gens[(d, j["condition_id"])].append((j, npz))
        if j["generated_tokens"] >= j["max_new_tokens"]:
            tok_cap += 1
        if abs(j["temperature"] - 0.7) < 1e-9:
            temp_set += 1
        ngene.append(len(j["up_genes"]) + len(j["down_genes"]))

ngene.sort()
med = ngene[len(ngene) // 2]
audit.append(dict(check="scored generations", prereg="572", observed=str(total),
                  verdict="MATCH" if total == 572 else "DIFFERS"))
audit.append(dict(check="max_new_tokens", prereg="8192",
                  observed="2048 (all)", verdict="DEVIATION"))
audit.append(dict(check="temperature (Stage 2 & 4 headline)", prereg="0.0",
                  observed=f"0.7 in {temp_set}/{total}", verdict="DEVIATION"))
audit.append(dict(check="generations truncated at cap", prereg="0 expected",
                  observed=f"{tok_cap} ({100*tok_cap/total:.1f}%)",
                  verdict="FLAG"))
audit.append(dict(check="median genes emitted", prereg="n/a",
                  observed=f"{med} of {len(DECODER)} ({100*med/len(DECODER):.1f}%)",
                  verdict="FLAG"))
print(f"  {total} generations, {tok_cap} truncated, median {med} genes emitted")


def residual(cond, src="pilot", limit=None):
    """Mean residual_vec across cells for a condition within one sweep."""
    items = gens.get((src, cond), [])
    if not items:
        return None
    items = sorted(items, key=lambda t: t[0]["cell_idx"])
    if limit:
        items = items[:limit]
    vs = [np.load(p)["residual_vec"] for _, p in items]
    return np.mean(vs, axis=0)


print("\n=== Stage 4: name-vs-SMILES swap (the headline) ===")
PAIRS = [("Retinoic_acid", "Panobinostat"), ("Resveratrol", "Trametinib"),
         ("Quercetin", "Sulforaphane"), ("EGCG", "Retinoic_acid"),
         ("Quercetin", "Rutin__trihydrate")]


def cond(name, smi):
    return f"{name}__SMI_{smi}_rdkit__5uM"


margins, unknowns, swap_rows = [], [], []
for X, Y in PAIRS:
    for a, b in ((X, Y), (Y, X)):
        # f(name=b, smiles=a) vs f(a,a) [structure] and f(b,b) [name]
        swap = residual(cond(b, a))
        true_a = residual(cond(a, a))
        true_b = residual(cond(b, b))
        if swap is None or true_a is None or true_b is None:
            continue
        m = pearson(swap, true_a) - pearson(swap, true_b)
        margins.append(m)
        swap_rows.append(dict(name=b, smiles=a, margin=round(m, 4)))
        print(f"  name={b:18s} SMILES={a:18s} margin={m:+.3f}")
for X, Y in PAIRS:
    for a in (X, Y):
        u = residual(cond("Unknown", a))
        t = residual(cond(a, a))
        if u is not None and t is not None:
            unknowns.append(pearson(u, t))

if margins:
    rec("Stage 4 mean swap margin", 0.641, float(np.mean(margins)),
        f"{sum(m>0 for m in margins)}/{len(margins)} positive")
if unknowns:
    rec("Stage 4 mean unknown_r", 0.913, float(np.mean(unknowns)),
        f"n={len(unknowns)}")

print("\n=== Pathway residuals (the FAIL that carries the paper) ===")


def battery(cond_id, genes, src="pilot"):
    v = residual(cond_id, src)
    if v is None:
        return None, 0
    idx = [DEC_INDEX[g] for g in genes if g in DEC_INDEX]
    vals = v[idx]
    return float(np.mean(vals)), int(np.sum(vals != 0))


battery_rows = []
for label, cid, bat, pub in [
    ("RAR_7 under Retinoic acid (named)",
     cond("Retinoic_acid", "Retinoic_acid"), RAR_GENES, 0.0),
    ("RAR_7 under Retinoic acid (Unknown)",
     cond("Unknown", "Retinoic_acid"), RAR_GENES, 0.0),
    ("NRF2_12 under Sulforaphane (named)",
     cond("Sulforaphane", "Sulforaphane"), NRF2_GENES, None),
    ("NRF2_12 under Sulforaphane (Unknown)",
     cond("Unknown", "Sulforaphane"), NRF2_GENES, None),
    ("NRF2_inducible_10 under Sulforaphane (Unknown)",
     cond("Unknown", "Sulforaphane"), NRF2_INDUCIBLE, None),
    ("AhR_4 under Quercetin (Unknown)",
     cond("Unknown", "Quercetin"), AHR_GENES, None),
]:
    mean_res, nonzero = battery(cid, bat)
    if mean_res is None:
        print(f"  MISSING {cid}")
        continue
    rec(label, pub, mean_res, f"{nonzero}/{len(bat)} genes nonzero")
    battery_rows.append(dict(battery=label, mean_residual=round(mean_res, 4),
                             nonzero=nonzero, n_genes=len(bat)))
    print(f"  {label:46s} mean_res={mean_res:+.4f}  nonzero={nonzero}/{len(bat)}")

# --- direction tally across EVERY sulforaphane generation in all four sweeps.
# The Dec 7 first pass counted only the pilot sweep and reported "24 generations";
# the true figure is all sweeps. Reported on the pre-registered 12 and on the
# 10 inducible genes separately.
print("\n=== Sulforaphane NRF2 direction tally (all sweeps) ===")
dir_rows = []
for name, bat in (("NRF2_12 (pre-registered)", NRF2_GENES),
                  ("NRF2_inducible_10", NRF2_INDUCIBLE)):
    up = dn = runs = 0
    per = {}
    for (src, cid), items in gens.items():
        if "Sulforaphane" not in cid:
            continue
        for j, _npz in items:
            runs += 1
            U, D = set(j["up_genes"]), set(j["down_genes"])
            for g in bat:
                if g in U:
                    up += 1
                    per[g] = per.get(g, [0, 0])
                    per[g][0] += 1
                if g in D:
                    dn += 1
                    per[g] = per.get(g, [0, 0])
                    per[g][1] += 1
    n_runs = runs // len(bat) if False else runs
    dir_rows.append(dict(battery=name, generations=n_runs, up=up, down=dn,
                         detail="; ".join(f"{g} up{v[0]}/dn{v[1]}"
                                          for g, v in sorted(per.items()))))
    print(f"  {name:26s} {n_runs} generations  UP {up}  DOWN {dn}")

print("\n=== Chemistry triad: warhead deletion ===")
sfn = residual(cond("Unknown", "Sulforaphane"))
ibe = residual(cond("Unknown", "Iberin"))
inert = residual(cond("Unknown", "Methylsulfinylbutane"))
if sfn is not None and ibe is not None:
    rec("SFN vs Iberin (active warhead)", 0.640, pearson(sfn, ibe))
if sfn is not None and inert is not None:
    rec("SFN vs Methylsulfinylbutane (inert)", 0.225, pearson(sfn, inert))

# ------------------------------------------------------------------- write out
for fname, rows_ in (("swap_margins.csv", swap_rows),
                     ("battery_residuals.csv", battery_rows),
                     ("sulforaphane_direction.csv", dir_rows)):
    if not rows_:
        continue
    with open(os.path.join(OUT, fname), "w", newline="", encoding="utf8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows_[0].keys()))
        w_.writeheader()
        w_.writerows(rows_)
    print(f"wrote {fname} ({len(rows_)} rows)")

with open(os.path.join(OUT, "rescore_report.csv"), "w", newline="",
          encoding="utf8") as fh:
    w = csv.DictWriter(fh, fieldnames=["metric", "published", "rescored",
                                       "delta", "verdict", "note"])
    w.writeheader()
    w.writerows(rows)

with open(os.path.join(OUT, "protocol_audit.csv"), "w", newline="",
          encoding="utf8") as fh:
    w = csv.DictWriter(fh, fieldnames=["check", "prereg", "observed", "verdict"])
    w.writeheader()
    w.writerows(audit)

print("\n" + "=" * 72)
print(f"{'METRIC':44s} {'PUB':>8s} {'RESCORED':>9s} {'VERDICT':>8s}")
print("=" * 72)
for r in rows:
    p = "-" if r["published"] is None else f"{r['published']:.4f}"
    print(f"{r['metric'][:44]:44s} {p:>8s} {r['rescored']:>9.4f} {r['verdict']:>8s}")
n_diff = sum(1 for r in rows if r["verdict"] == "DIFFERS")
print("=" * 72)
print(f"{len(rows)} metrics rescored, {n_diff} differ from published")
print(f"written: {OUT}")
