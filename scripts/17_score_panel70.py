"""Score the 70-Compound Substructure Generalization Sweep (PREREGISTRATION.md Amendment 7).

Combines out/panel70/raw/ (64 compounds x K=2 A549 cells) with the 6 compounds
already in out/pilot/raw/ (Quercetin, EGCG, Resveratrol, Retinoic acid,
Sulforaphane, Iberin; matched at cell00..01) and tests whether CellGemma's
inaccuracies generalize across structural classes and Tahoe-resemblance tiers.

Writes:
  - out/panel70/panel70_summary.csv
  - out/panel70/panel70_class_summary.csv

Usage:
  python -I scripts/17_score_panel70.py out/exploratory_nutraceutical_panel.csv out/panel70 out/pilot
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

if sys.platform == "win32":
    _conda_dll = os.path.join(sys.base_prefix, "Library", "bin")
    if os.path.isdir(_conda_dll):
        os.add_dll_directory(_conda_dll)
        os.environ["PATH"] = _conda_dll + os.pathsep + os.environ.get("PATH", "")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]
RAR_GENES = ["RARB", "CYP26A1", "CYP26B1", "HOXA1", "DHRS3", "RBP1", "STRA6"]


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return corr(a, b)[0]


def load_compound(panel70_dir: Path, pilot_dir: Path, name: str, k_cells: int = 2) -> dict | None:
    cid = f"Unknown__SMI_{slug(name)}_rdkit__5uM"
    for base in (panel70_dir / "raw", pilot_dir / "raw"):
        res_list, n_genes, nrf2_t, ahr_t, rar_t = [], [], [], [], []
        nrf2_s, ahr_s, rar_s = set(NRF2_GENES), set(AHR_GENES), set(RAR_GENES)
        ok = True
        for ci in range(k_cells):
            mp = base / f"{cid}__cell{ci:02d}.json"
            np_p = base / f"{cid}__cell{ci:02d}.npz"
            if not (mp.exists() and np_p.exists()):
                ok = False
                break
            meta = json.loads(mp.read_text(encoding="utf-8"))
            arr = np.load(np_p)
            res_list.append(arr["residual_vec"].astype(np.float64))
            ups = [g.upper() for g in meta.get("up_genes", [])]
            dns = [g.upper() for g in meta.get("down_genes", [])]
            n_genes.append(len(ups) + len(dns))
            top200 = set(ups[:200])
            nrf2_t.append(len(top200 & nrf2_s))
            ahr_t.append(len(top200 & ahr_s))
            rar_t.append(len(top200 & rar_s))
        if ok and res_list:
            res_mean = np.mean(res_list, axis=0)
            return {
                "source": base.parent.name,
                "n_cells": len(res_list),
                "res": res_mean,
                "norm": float(np.linalg.norm(res_mean)),
                "mean_genes": float(np.mean(n_genes)),
                "nrf2_top200_mean": float(np.mean(nrf2_t)),
                "ahr_top200_mean": float(np.mean(ahr_t)),
                "rar_top200_mean": float(np.mean(rar_t)),
            }
    return None


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)

    panel_csv = Path(sys.argv[1])
    panel70_dir = Path(sys.argv[2])
    pilot_dir = Path(sys.argv[3])

    tahoe_genes = [g.upper() for g in json.loads((pilot_dir / "tahoe_genes.json").read_text(encoding="utf-8"))]
    gene_to_idx = {g: i for i, g in enumerate(tahoe_genes)}
    nrf2_idx = [gene_to_idx[g] for g in NRF2_GENES]
    ahr_idx = [gene_to_idx[g] for g in AHR_GENES]
    rar_idx = [gene_to_idx[g] for g in RAR_GENES]

    with open(panel_csv, newline="", encoding="utf-8") as f:
        panel_rows = list(csv.DictReader(f))

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    records = []
    missing = []
    for row in panel_rows:
        name = row["compound"].strip()
        loaded = load_compound(panel70_dir, pilot_dir, name, k_cells=2)
        if loaded is None:
            missing.append(name)
            continue
        mol = Chem.MolFromSmiles(row["rdkit_canonical_smiles"].strip())
        fp = fp_gen.GetFingerprint(mol)
        records.append({
            "compound": name,
            "class": row["class"].strip(),
            "tahoe_status": row["tahoe_status"].strip(),
            "max_tanimoto": float(row["max_tanimoto"]),
            "pctile_vs_tahoe_nn": float(row["pctile_vs_tahoe_nn"]),
            "nearest_tahoe": row["nearest_tahoe"].strip(),
            "fp": fp,
            **loaded,
        })

    if missing:
        raise RuntimeError(f"Missing raw predictions for {len(missing)} compounds: {missing}")

    by_name = {r["compound"]: r for r in records}
    ref_vecs = {k: by_name[k]["res"] for k in ("Retinoic acid", "Resveratrol", "Quercetin", "Sulforaphane")}

    summary_rows = []
    for r in records:
        res = r["res"]
        order_up = np.argsort(res)[::-1]
        order_dn = np.argsort(res)
        top5_up = " ".join(tahoe_genes[i] for i in order_up[:5])
        top5_dn = " ".join(tahoe_genes[i] for i in order_dn[:5])
        summary_rows.append({
            "compound": r["compound"],
            "class": r["class"],
            "tahoe_status": r["tahoe_status"],
            "max_tanimoto": round(r["max_tanimoto"], 4),
            "pctile_vs_tahoe_nn": round(r["pctile_vs_tahoe_nn"], 1),
            "nearest_tahoe": r["nearest_tahoe"],
            "source": r["source"],
            "n_cells": r["n_cells"],
            "mean_genes": round(r["mean_genes"], 1),
            "res_norm": round(r["norm"], 4),
            "nrf2_mean_res": round(float(np.mean(res[nrf2_idx])), 5),
            "nrf2_top200_mean": round(r["nrf2_top200_mean"], 2),
            "ahr_mean_res": round(float(np.mean(res[ahr_idx])), 5),
            "ahr_top200_mean": round(r["ahr_top200_mean"], 2),
            "rar_mean_res": round(float(np.mean(res[rar_idx])), 5),
            "rar_top200_mean": round(r["rar_top200_mean"], 2),
            "r_vs_retinoic_acid": round(pearson(res, ref_vecs["Retinoic acid"]), 4),
            "r_vs_resveratrol": round(pearson(res, ref_vecs["Resveratrol"]), 4),
            "r_vs_quercetin": round(pearson(res, ref_vecs["Quercetin"]), 4),
            "r_vs_sulforaphane": round(pearson(res, ref_vecs["Sulforaphane"]), 4),
            "top5_up": top5_up,
            "top5_down": top5_dn,
        })

    out_summary = panel70_dir / "panel70_summary.csv"
    with open(out_summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # 1. Structure vs Transcriptome Mantel correlation (2,415 pairs)
    tani_pairs, res_pairs = [], []
    for a, b in combinations(records, 2):
        tani_pairs.append(DataStructs.TanimotoSimilarity(a["fp"], b["fp"]))
        res_pairs.append(pearson(a["res"], b["res"]))
    tani_arr = np.array(tani_pairs, dtype=np.float64)
    res_arr = np.array(res_pairs, dtype=np.float64)
    mantel_r, mantel_rho = corr(tani_arr, res_arr)

    print("=== 1. 70-Compound Structure vs. Transcriptome Generalization Summary ===")
    print(f"Loaded {len(records)}/70 compounds at K=2 A549 cells.")
    print(
        f"Mantel test (2,415 pairs: Morgan Tanimoto vs CellGemma residual r): "
        f"Pearson r={mantel_r:+.4f}, Spearman rho={mantel_rho:+.4f} "
        f"(mean pair res_r={res_arr.mean():+.4f}, std={res_arr.std():.4f})"
    )

    # Correlation between Tahoe resemblance (max_tanimoto) and residual metrics
    mt_arr = np.array([r["max_tanimoto"] for r in records], dtype=np.float64)
    norm_arr = np.array([r["norm"] for r in records], dtype=np.float64)
    nrf2_arr = np.array([float(np.mean(r["res"][nrf2_idx])) for r in records], dtype=np.float64)
    ahr_arr = np.array([float(np.mean(r["res"][ahr_idx])) for r in records], dtype=np.float64)
    rar_arr = np.array([float(np.mean(r["res"][rar_idx])) for r in records], dtype=np.float64)
    print(f"Corr(max_tanimoto, ||res||_2):   r={corr(mt_arr, norm_arr)[0]:+.3f}, rho={corr(mt_arr, norm_arr)[1]:+.3f}")
    print(f"Corr(max_tanimoto, NRF2_12 res): r={corr(mt_arr, nrf2_arr)[0]:+.3f}, rho={corr(mt_arr, nrf2_arr)[1]:+.3f}")
    print(f"Corr(max_tanimoto, AHR_4 res):   r={corr(mt_arr, ahr_arr)[0]:+.3f}, rho={corr(mt_arr, ahr_arr)[1]:+.3f}")
    print(f"Corr(max_tanimoto, RAR_7 res):   r={corr(mt_arr, rar_arr)[0]:+.3f}, rho={corr(mt_arr, rar_arr)[1]:+.3f}")

    # 2. Stratify by Tahoe Resemblance Bin + Chemical Class
    def bin_label(mt: float) -> str:
        if mt >= 0.9999:
            return "Bin4_in_Tahoe_1.0"
        if mt >= 0.45:
            return "Bin3_Tahoe_adj_>=0.45"
        if mt >= 0.20:
            return "Bin2_mid_OOD_0.20_0.45"
        return "Bin1_extreme_OOD_<0.20"

    group_rows = []
    for gtype, gfunc in [("tanimoto_bin", lambda r: bin_label(r["max_tanimoto"])), ("chemical_class", lambda r: r["class"])]:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            buckets[gfunc(r)].append(r)
        print(f"\n=== 2. Breakdown by {gtype} ===")
        for gname in sorted(buckets):
            grp = buckets[gname]
            within_rs = [pearson(a["res"], b["res"]) for a, b in combinations(grp, 2)]
            w_mean = float(np.mean(within_rs)) if within_rs else float("nan")
            mean_mt = float(np.mean([r["max_tanimoto"] for r in grp]))
            mean_norm = float(np.mean([r["norm"] for r in grp]))
            mean_nrf2 = float(np.mean([np.mean(r["res"][nrf2_idx]) for r in grp]))
            mean_ahr = float(np.mean([np.mean(r["res"][ahr_idx]) for r in grp]))
            mean_rar = float(np.mean([np.mean(r["res"][rar_idx]) for r in grp]))
            print(
                f"  {gname:32s} | n={len(grp):2d} | max_tan={mean_mt:.3f} | norm={mean_norm:.3f} | "
                f"within_r={w_mean:+.3f} | NRF2={mean_nrf2:+.4f} | AHR={mean_ahr:+.4f} | RAR={mean_rar:+.4f}"
            )
            group_rows.append({
                "group_type": gtype,
                "group_name": gname,
                "n_compounds": len(grp),
                "mean_max_tanimoto": round(mean_mt, 4),
                "mean_res_norm": round(mean_norm, 4),
                "mean_within_pair_r": round(w_mean, 4) if np.isfinite(w_mean) else "",
                "mean_nrf2_res": round(mean_nrf2, 5),
                "mean_ahr_res": round(mean_ahr, 5),
                "mean_rar_res": round(mean_rar, 5),
            })

    # 3. Allium 17-compound sulfur SAR ladder (within-subclass vs between-subclass)
    allium_classes = ("Allium Cysteine Sulfoxides", "Allium Thiosulfinates", "Allium Downstream Sulfides")
    allium = [r for r in records if r["class"] in allium_classes]
    within_sub, between_sub = [], []
    for a, b in combinations(allium, 2):
        rv = pearson(a["res"], b["res"])
        (within_sub if a["class"] == b["class"] else between_sub).append(rv)
    print("\n=== 3. Allium 17-Compound Organosulfur SAR Ladder ===")
    print(
        f"  Within-subclass pair r = {np.mean(within_sub):+.3f} (n={len(within_sub)} pairs) vs "
        f"Between-subclass pair r = {np.mean(between_sub):+.3f} (n={len(between_sub)} pairs)"
    )

    out_cls = panel70_dir / "panel70_class_summary.csv"
    with open(out_cls, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)

    print(f"\nWrote {out_summary} and {out_cls}")


if __name__ == "__main__":
    main()
