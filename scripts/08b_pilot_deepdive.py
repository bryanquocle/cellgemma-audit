"""Zero-GPU local deep-dive on the Phase 2 pilot outputs:
1. Chemistry triad pairwise residual Pearson r, RBO, and L2 norms
2. Absent nutraceuticals vs. 1-NN training neighbours (EGCG vs Gallic acid, Quercetin vs Rutin)
3. Pre-specified gene-set residuals (RAR, AhR, NRF2) + top-200 up/down hit counts
4. Top-10 predicted upregulated (+) and downregulated (-) residual genes for key conditions

Usage:
  python -I scripts/08b_pilot_deepdive.py out/pilot
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RAR_GENES = ["RARB", "CYP26A1", "CYP26B1", "HOXA1", "DHRS3", "RBP1", "STRA6"]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]
NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]


def rbo(list1: list[str], list2: list[str], p: float = 0.98, depth: int = 200) -> float:
    """Rank-Biased Overlap on two ranked gene token lists."""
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
        summation += (len(seen1 & seen2) / d) * (p ** (d - 1))
    return (1.0 - p) * summation


def signed_tokens(meta: dict) -> list[str]:
    out, seen = [], set()
    for tok in meta.get("raw_text", "").split():
        if len(tok) >= 2 and tok[0] in ("+", "-"):
            t = tok[0] + tok[1:].upper()
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


def load_condition(pilot_dir: Path, cid: str) -> dict:
    raw = pilot_dir / "raw"
    metas = sorted(raw.glob(f"{cid}__cell*.json"))
    if not metas:
        raise FileNotFoundError(f"No condition files found for {cid} under {raw}")
    res_list, lfc_list, tok_lists, up_lists, dn_lists = [], [], [], [], []
    for m in metas:
        np_path = m.with_suffix(".npz")
        if not np_path.exists():
            raise FileNotFoundError(f"Missing npz file: {np_path}")
        meta = json.loads(m.read_text(encoding="utf-8"))
        arr = np.load(np_path)
        res_list.append(arr["residual_vec"])
        lfc_list.append(arr["predicted_lfc"])
        tok_lists.append(signed_tokens(meta))
        up_lists.append([g.upper() for g in meta.get("up_genes", [])])
        dn_lists.append([g.upper() for g in meta.get("down_genes", [])])
    res_mean = np.mean(res_list, axis=0)
    lfc_mean = np.mean(lfc_list, axis=0)
    return {
        "cid": cid,
        "n_cells": len(metas),
        "res": res_mean,
        "lfc": lfc_mean,
        "norm": float(np.linalg.norm(res_mean)),
        "toks": tok_lists,
        "ups": up_lists,
        "dns": dn_lists,
    }


def pair_r_and_rbo(c1: dict, c2: dict) -> tuple[float, float]:
    a, b = c1["res"], c2["res"]
    r = float(np.corrcoef(a, b)[0, 1])
    n = min(len(c1["toks"]), len(c2["toks"]))
    rb = float(np.mean([rbo(c1["toks"][i], c2["toks"][i]) for i in range(n)]))
    return r, rb


def find_rutin_cid(pilot_dir: Path) -> str:
    matches = sorted((pilot_dir / "raw").glob("Rutin*__SMI_Rutin*__5uM__cell00.json"))
    if not matches:
        raise FileNotFoundError("Could not find Rutin condition files matching Rutin*__SMI_Rutin*__5uM__cell00.json")
    return matches[0].name.replace("__cell00.json", "")


def main() -> None:
    pilot_dir = Path(sys.argv[1])
    genes = json.loads((pilot_dir / "tahoe_genes.json").read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(genes)}

    # --- Section 1: Chemistry Triad ---
    triad_cids = {
        "Sulforaphane (named)": "Sulforaphane__SMI_Sulforaphane_rdkit__5uM",
        "Sulforaphane (Unknown)": "Unknown__SMI_Sulforaphane_rdkit__5uM",
        "Iberin (Unknown)": "Unknown__SMI_Iberin_rdkit__5uM",
        "Methylsulfinylbutane (Unk)": "Unknown__SMI_Methylsulfinylbutane_rdkit__5uM",
    }
    triad = {label: load_condition(pilot_dir, cid) for label, cid in triad_cids.items()}
    triad_keys = list(triad.keys())

    print("=== 1. Chemistry Triad Pairwise Residual Pearson r / RBO & L2 Norms ===")
    print("  L2 norms:")
    for k in triad_keys:
        print(f"    {k:28s}: norm={triad[k]['norm']:.4f} (n_cells={triad[k]['n_cells']})")
    print("\n  Pairwise Pearson r (upper/all) and RBO (in parens):")
    header = "  " + " " * 28 + "  ".join(f"{k[:14]:>15s}" for k in triad_keys)
    print(header)
    for a in triad_keys:
        cells = []
        for b in triad_keys:
            r, rb = pair_r_and_rbo(triad[a], triad[b])
            cells.append(f"{r:+.3f} ({rb:.3f})")
        print(f"  {a:28s}" + "  ".join(f"{c:>15s}" for c in cells))

    # --- Section 2: Absent Nutraceuticals vs 1-NN Training Neighbours ---
    rutin_cid = find_rutin_cid(pilot_dir)
    egcg = load_condition(pilot_dir, "EGCG__SMI_EGCG_rdkit__5uM")
    egcg_u = load_condition(pilot_dir, "Unknown__SMI_EGCG_rdkit__5uM")
    gal = load_condition(pilot_dir, "Gallic_acid__SMI_Gallic_acid_rdkit__5uM")
    gal_u = load_condition(pilot_dir, "Unknown__SMI_Gallic_acid_rdkit__5uM")
    quer = load_condition(pilot_dir, "Quercetin__SMI_Quercetin_rdkit__5uM")
    quer_u = load_condition(pilot_dir, "Unknown__SMI_Quercetin_rdkit__5uM")
    rut = load_condition(pilot_dir, rutin_cid)
    rut_u_matches = sorted((pilot_dir / "raw").glob("Unknown__SMI_Rutin*__5uM__cell00.json"))
    if not rut_u_matches:
        raise FileNotFoundError("Could not find Unknown Rutin condition files")
    rut_u = load_condition(pilot_dir, rut_u_matches[0].name.replace("__cell00.json", ""))

    print("\n=== 2. Absent Nutraceuticals vs. 1-NN Training Neighbours ===")
    for label, c1, c2 in [
        ("EGCG vs Gallic acid (named)", egcg, gal),
        ("EGCG vs Gallic acid (Unknown)", egcg_u, gal_u),
        ("Quercetin vs Rutin (named)", quer, rut),
        ("Quercetin vs Rutin (Unknown)", quer_u, rut_u),
    ]:
        r, rb = pair_r_and_rbo(c1, c2)
        print(
            f"  {label:32s}: r={r:+.3f}, RBO={rb:.3f} | "
            f"norms: {c1['norm']:.3f} vs {c2['norm']:.3f}"
        )

    # --- Section 3: Pre-Specified Gene-Set Residuals ---
    print("\n=== 3. Pre-Specified Gene-Set Residuals (mean across 5 A549 cells) ===")

    ra = load_condition(pilot_dir, "Retinoic_acid__SMI_Retinoic_acid_rdkit__5uM")
    ra_u = load_condition(pilot_dir, "Unknown__SMI_Retinoic_acid_rdkit__5uM")
    print("\n  [RAR] Retinoic acid (named vs Unknown):")
    for g in RAR_GENES:
        i = g2i[g]
        up_n = sum(g in u[:200] for u in ra["ups"])
        dn_n = sum(g in d[:200] for d in ra["dns"])
        up_u = sum(g in u[:200] for u in ra_u["ups"])
        dn_u = sum(g in d[:200] for d in ra_u["dns"])
        print(
            f"    {g:8s}: named res={ra['res'][i]:+.4f} lfc={ra['lfc'][i]:+.4f} (up200={up_n}/5, dn200={dn_n}/5) | "
            f"Unk res={ra_u['res'][i]:+.4f} lfc={ra_u['lfc'][i]:+.4f} (up200={up_u}/5, dn200={dn_u}/5)"
        )

    print("\n  [AhR] Quercetin (named vs Unknown) vs Rutin (named):")
    for g in AHR_GENES:
        i = g2i[g]
        q_up = sum(g in u[:200] for u in quer["ups"])
        q_dn = sum(g in d[:200] for d in quer["dns"])
        qu_up = sum(g in u[:200] for u in quer_u["ups"])
        qu_dn = sum(g in d[:200] for d in quer_u["dns"])
        r_up = sum(g in u[:200] for u in rut["ups"])
        r_dn = sum(g in d[:200] for d in rut["dns"])
        print(
            f"    {g:8s}: Quer res={quer['res'][i]:+.4f} (up={q_up}/5,dn={q_dn}/5) | "
            f"Quer_Unk res={quer_u['res'][i]:+.4f} (up={qu_up}/5,dn={qu_dn}/5) | "
            f"Rutin res={rut['res'][i]:+.4f} (up={r_up}/5,dn={r_dn}/5)"
        )

    print("\n  [NRF2] Chemistry Triad (residuals + top-200 up/down hits):")
    for g in NRF2_GENES:
        i = g2i[g]
        parts = []
        for k in triad_keys:
            c = triad[k]
            up_h = sum(g in u[:200] for u in c["ups"])
            dn_h = sum(g in d[:200] for d in c["dns"])
            short = k.split(" ")[0][:5] + ("_U" if "Unk" in k else "_N")
            parts.append(f"{short}={c['res'][i]:+.4f}({up_h}+/{dn_h}-)")
        print(f"    {g:8s}: " + " | ".join(parts))

    # --- Section 4: Top-10 Up and Down Residual Genes ---
    print("\n=== 4. Top-10 Predicted Upregulated (+) and Downregulated (-) Residual Genes ===")
    top_targets = [
        ("Retinoic acid (named)", ra),
        ("Unknown + Quercetin", quer_u),
        ("Unknown + EGCG", egcg_u),
        ("Unknown + Sulforaphane", triad["Sulforaphane (Unknown)"]),
    ]
    for label, c in top_targets:
        res = c["res"]
        up_idx = np.argsort(-res)[:10]
        dn_idx = np.argsort(res)[:10]
        up_str = ", ".join(f"{genes[i]}({res[i]:+.3f})" for i in up_idx)
        dn_str = ", ".join(f"{genes[i]}({res[i]:+.3f})" for i in dn_idx)
        print(f"\n  [{label}] (norm={c['norm']:.3f})")
        print(f"    Top-10 UP  : {up_str}")
        print(f"    Top-10 DOWN: {dn_str}")


if __name__ == "__main__":
    main()
