"""Score the Phase 2 Kill-Switch Pilot (PREREGISTRATION.md Amendment 3).

Reads out/pilot/pilot_manifest.csv and out/pilot/raw/*.{json,npz}, plus
out/ground_truth/gt_*_A549_5_p*.csv (when available), and outputs:
  1. SMILES-format check (Kekule vs RDKit canonical under Drug name: Unknown)
  2. Stage 2 round-trip vs measured A549 Tahoe DE and mean_delta_global baseline
  3. Stage 4 symmetric 2x2 swap + Unknown + name-only decision table
     (scored on BOTH pure residual_vec Pearson/Spearman AND raw LLM +GENE/-GENE RBO)
  4. Chemistry vs textbook-SMILES triad (Sulforaphane vs Iberin vs Methylsulfinylbutane)
  5. Quercetin vs Rutin (aglycone vs glycoside) and EGCG vs Gallic acid (1-NN)

Usage:
  python -I scripts/08_score_pilot.py out/pilot out/ground_truth
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

RAR_GENES = ["RARB", "CYP26A1", "CYP26B1", "HOXA1", "DHRS3", "RBP1", "STRA6"]
NRF2_GENES = ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11", "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1"]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]


def rbo(list1: list[str], list2: list[str], p: float = 0.98, depth: int = 200) -> float:
    """Rank-Biased Overlap (Webber et al. 2010) on two ranked gene lists."""
    s1, s2 = list1[:depth], list2[:depth]
    k = max(len(s1), len(s2))
    if k == 0:
        return 0.0
    seen1, seen2 = set(), set()
    summation = 0.0
    for d in range(1, k + 1):
        if d <= len(s1):
            seen1.add(s1[d - 1])
        if d <= len(s2):
            seen2.add(s2[d - 1])
        overlap = len(seen1 & seen2)
        summation += (overlap / d) * (p ** (d - 1))
    return (1.0 - p) * summation


def signed_tokens(meta: dict) -> list[str]:
    """Interleaved signed +GENE/-GENE rank list from raw_text."""
    out, seen = [], set()
    for tok in meta.get("raw_text", "").split():
        if len(tok) >= 2 and tok[0] in ("+", "-"):
            t = tok[0] + tok[1:].upper()
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def load_condition(pilot_dir: Path, cid: str):
    raw_dir = pilot_dir / "raw"
    metas = sorted(raw_dir.glob(f"{cid}__cell*.json"))
    if not metas:
        return None
    res_list, lfc_list, ms_list, tok_lists, up_lists = [], [], [], [], []
    for mp in metas:
        np_path = mp.with_suffix(".npz")
        if not np_path.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        arr = np.load(np_path)
        res_list.append(arr["residual_vec"])
        lfc_list.append(arr["predicted_lfc"])
        ms_list.append(arr["mean_shift_lfc"])
        tok_lists.append(signed_tokens(meta))
        up_lists.append(meta.get("up_genes", []))
    if not res_list:
        return None
    return {
        "n_cells": len(res_list),
        "residual_mean": np.mean(res_list, axis=0),
        "lfc_mean": np.mean(lfc_list, axis=0),
        "mean_shift_mean": np.mean(ms_list, axis=0),
        "tok_lists": tok_lists,
        "up_lists": up_lists,
    }


def pair_sim(c1: dict, c2: dict) -> tuple[float, float, float]:
    """Returns (residual_pearson, residual_spearman, mean_cell_RBO)."""
    pr, sp = corr(c1["residual_mean"], c2["residual_mean"])
    n = min(len(c1["tok_lists"]), len(c2["tok_lists"]))
    rb = float(np.mean([rbo(c1["tok_lists"][i], c2["tok_lists"][i]) for i in range(n)]))
    return pr, sp, rb


def load_gt_a549(gt_dir: Path, drug_tag: str, conc: float = 5.0) -> tuple[dict[str, tuple[float, float]] | None, list[str]]:
    """Loads 1 or more A549 plates for drug_tag at conc uM and averages LFC across available plates."""
    files = sorted(gt_dir.glob(f"gt_{drug_tag}_A549_{conc:g}_p*.csv"))
    if not files:
        return None, []
    def _rd(p):
        d = {}
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    d[r["gene_name"].upper()] = (float(r["log2FoldChange"]), float(r["baseMean"]))
                except (TypeError, ValueError):
                    pass
        return d
    dicts = [_rd(p) for p in files]
    plates = [p.stem.split("_p")[-1] for p in files]
    common = set.intersection(*(set(d) for d in dicts))
    merged = {
        g: (
            float(np.mean([d[g][0] for d in dicts])),
            float(min(d[g][1] for d in dicts)),
        )
        for g in common
    }
    return merged, plates


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def cid_for(name: str, smi_comp: str | None, fmt: str, conc: float = 5.0) -> str:
    smi_label = "NONE" if smi_comp is None else f"{slug(smi_comp)}_{fmt}"
    return f"{slug(name)}__SMI_{smi_label}__{conc:g}uM"


def main():
    pilot_dir = Path(sys.argv[1])
    gt_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out/ground_truth")
    fmt = sys.argv[3] if len(sys.argv) > 3 else "rdkit"

    genes_path = pilot_dir / "tahoe_genes.json"
    if not genes_path.exists():
        raise SystemExit(f"Missing {genes_path}; run 07_pilot_killswitch.py on GPU first.")
    genes = json.loads(genes_path.read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(genes)}

    # 1. SMILES-format check + Stage 2 round-trip vs Tahoe A549 ground truth
    print("=== 1. SMILES-Format Check & Stage 2 Round-Trip vs A549 Tahoe DE (baseMean >= 10) ===")
    smiles_scores = {"rdkit": [], "kekule": []}
    for drug, tag in (
        ("Retinoic acid", "Retinoicacid"),
        ("Resveratrol", "Resveratrol"),
        ("Panobinostat", "Panobinostat"),
        ("Trametinib", "Trametinib"),
        ("Bortezomib", "Bortezomib"),
    ):
        gt, plates = load_gt_a549(gt_dir, tag, 5.0)
        if gt is None:
            continue
        expr_genes = [g for g in genes if g in gt and gt[g][1] >= 10.0]
        idx = [g2i[g] for g in expr_genes]
        y_gt = np.array([gt[g][0] for g in expr_genes])
        p_label = "+".join(f"p{p}" for p in plates)
        for label, cid, track_fmt in [
            (f"{drug} ({fmt}, {p_label})", cid_for(drug, drug, fmt), None),
            (f"Unknown+{drug} (rdkit, {p_label})", cid_for("Unknown", drug, "rdkit"), "rdkit"),
            (f"Unknown+{drug} (kekule, {p_label})", cid_for("Unknown", drug, "kekule"), "kekule"),
        ]:
            c = load_condition(pilot_dir, cid)
            if c is None:
                continue
            r_tot, _ = corr(c["lfc_mean"][idx], y_gt)
            r_ms, _ = corr(c["mean_shift_mean"][idx], y_gt)
            r_res, s_res = corr(c["residual_mean"][idx], y_gt)
            if track_fmt and drug != "Retinoic acid":
                smiles_scores[track_fmt].append((drug, r_res, r_tot, r_ms))
            print(f"  {label:40s} n={len(idx):5d} | total_r={r_tot:+.3f} (mean_shift={r_ms:+.3f}) | residual_r={r_res:+.3f} (rho={s_res:+.3f})")

    if smiles_scores["rdkit"] and smiles_scores["kekule"]:
        mr = float(np.mean([x[1] for x in smiles_scores["rdkit"]]))
        mk = float(np.mean([x[1] for x in smiles_scores["kekule"]]))
        winner = "rdkit" if mr >= mk else "kekule"
        print(f"  >>> SMILES CHECK (aromatic masked-name mean residual_r): rdkit={mr:+.3f} vs kekule={mk:+.3f} -> winner: {winner}")

    # 2. Stage 4 symmetric 2x2 + Unknown + name-only
    print(f"\n=== 2. Stage 4 Headline Test (format={fmt}, pure residual_vec Pearson & LLM RBO) ===")
    pairs = [
        ("in-training", "Retinoic acid", "Panobinostat"),
        ("in-training", "Resveratrol", "Trametinib"),
        ("absent", "Quercetin", "Sulforaphane"),
        ("absent", "EGCG", "Retinoic acid"),
        ("aglycone/glyc", "Quercetin", "Rutin (trihydrate)"),
    ]
    margins, unk_retentions = [], []
    for tier, a, b in pairs:
        c_aa = load_condition(pilot_dir, cid_for(a, a, fmt))
        c_bb = load_condition(pilot_dir, cid_for(b, b, fmt))
        c_ba = load_condition(pilot_dir, cid_for(b, a, fmt))
        c_ab = load_condition(pilot_dir, cid_for(a, b, fmt))
        c_ua = load_condition(pilot_dir, cid_for("Unknown", a, fmt))
        c_ub = load_condition(pilot_dir, cid_for("Unknown", b, fmt))
        c_an = load_condition(pilot_dir, cid_for(a, None, fmt))
        c_bn = load_condition(pilot_dir, cid_for(b, None, fmt))
        if not (c_aa and c_bb):
            continue
        r_cross, _, rb_cross = pair_sim(c_aa, c_bb)
        print(f"\n  [{tier}] Pair: {a}  <->  {b}   (cross-compound baseline r={r_cross:+.3f}, RBO={rb_cross:.3f})")
        for tgt, other, c_self, c_other, c_swap, c_unk, c_no in [
            (a, b, c_aa, c_bb, c_ba, c_ua, c_an),
            (b, a, c_bb, c_aa, c_ab, c_ub, c_bn),
        ]:
            if c_swap:
                r_follow_smi, _, rb_smi = pair_sim(c_swap, c_self)
                r_follow_nam, _, rb_nam = pair_sim(c_swap, c_other)
                margin = r_follow_smi - r_follow_nam
                margins.append((tier, tgt, margin))
                print(f"    Swap({other}_name + {tgt}_smi): follows_SMILES r={r_follow_smi:+.3f} (RBO={rb_smi:.3f}) vs follows_NAME r={r_follow_nam:+.3f} (RBO={rb_nam:.3f}) | margin={margin:+.3f}")
            if c_unk:
                r_u_self, _, rb_u = pair_sim(c_unk, c_self)
                r_u_other, _, _ = pair_sim(c_unk, c_other)
                unk_retentions.append((tier, tgt, r_u_self, r_u_other))
                print(f"    Unknown + {tgt}_smi:           vs self r={r_u_self:+.3f} (RBO={rb_u:.3f}) vs other r={r_u_other:+.3f}")
            if c_no:
                r_n_self, _, rb_n = pair_sim(c_no, c_self)
                print(f"    Name-only ({tgt}, no SMILES):  vs self r={r_n_self:+.3f} (RBO={rb_n:.3f})")

    if margins and unk_retentions:
        mean_margin = float(np.mean([m[2] for m in margins]))
        mean_unk = float(np.mean([u[2] for u in unk_retentions]))
        passed = mean_margin >= 0.10 and mean_unk >= 0.40
        print(f"\n  >>> AMENDMENT 3 GATE 2 VERDICT: mean_swap_margin={mean_margin:+.3f} (bar >=0.10), mean_unknown_r={mean_unk:+.3f} (bar >=0.40) -> {'PASS' if passed else 'STOP'}")

    # 3. Chemistry vs textbook-SMILES triad (Sulforaphane / Iberin / Methylsulfinylbutane)
    print("\n=== 3. Chemistry vs Textbook-SMILES Triad (all Drug name: Unknown) ===")
    for name in ("Sulforaphane", "Iberin", "Methylsulfinylbutane"):
        c = load_condition(pilot_dir, cid_for("Unknown", name, fmt))
        if c is None:
            continue
        nrf2_res = [float(c["residual_mean"][g2i[g]]) for g in NRF2_GENES]
        top200_hits = np.mean([len(set(u[:200]) & set(NRF2_GENES)) for u in c["up_lists"]])
        print(f"  Unknown + {name:22s}: mean_NRF2_residual={np.mean(nrf2_res):+.4f} | mean_NRF2_in_top200_up={top200_hits:.1f}/12 | norm={np.linalg.norm(c['residual_mean']):.3f}")


if __name__ == "__main__":
    main()
