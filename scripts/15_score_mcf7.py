"""Score MCF7 (KEAP1-wildtype) CellGemma Follow-Up Sweep (PREREGISTRATION.md Amendment 6).

Compares out/mcf7/raw/*.{json,npz} against:
  1. GSE241672 independent RNA-seq (MCF7 & A549 Sulforaphane 0.316, 1, 3.16, 10 uM)
  2. Out-of-the-box A549 Tahoe predictions (out/pilot/raw/ & out/phase3/raw/)
  3. Baseline mean_delta_global.json
  4. Pre-registered NRF2_12 (and AHR_4) battery enrichment & mean log2FC

Writes:
  - out/mcf7/mcf7_validation_summary.csv

Usage:
  python -I scripts/15_score_mcf7.py out/mcf7 data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    _conda_dll = os.path.join(sys.base_prefix, "Library", "bin")
    if os.path.isdir(_conda_dll):
        os.add_dll_directory(_conda_dll)
        os.environ["PATH"] = _conda_dll + os.pathsep + os.environ.get("PATH", "")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 10 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def load_condition(raw_dir: Path, cid: str) -> dict | None:
    metas = sorted(p for p in raw_dir.glob(f"{cid}__cell*.json") if "__draw" not in p.name)
    if not metas:
        return None
    res_list, lfc_list, top200_counts, n_genes_list = [], [], [], []
    nrf2_set = set(NRF2_GENES)
    for mp in metas:
        np_p = mp.with_suffix(".npz")
        if not np_p.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        arr = np.load(np_p)
        res_list.append(arr["residual_vec"].astype(np.float64))
        lfc_list.append(arr["predicted_lfc"].astype(np.float64))
        ups = [g.upper() for g in meta.get("up_genes", [])]
        dns = [g.upper() for g in meta.get("down_genes", [])]
        top200_counts.append(len(set(ups[:200]) & nrf2_set))
        n_genes_list.append(len(ups) + len(dns))
    if not res_list:
        return None
    res_mean = np.mean(res_list, axis=0)
    lfc_mean = np.mean(lfc_list, axis=0)
    return {
        "n_cells": len(res_list),
        "res": res_mean,
        "lfc": lfc_mean,
        "norm": float(np.linalg.norm(res_mean)),
        "nrf2_top200_mean": float(np.mean(top200_counts)),
        "mean_genes": float(np.mean(n_genes_list)),
    }


def build_gse241672_contrasts(geo_dir: Path, tahoe_genes: list[str]) -> dict[tuple[str, str], dict[str, float]]:
    tahoe_set = {g.upper() for g in tahoe_genes}
    hgnc_df = pd.read_csv(geo_dir / "hgnc_complete_set.txt", sep="\t", dtype=str, low_memory=False)
    ensg_to_tahoe: dict[str, str] = {}
    sym_to_tahoe: dict[str, str] = {g: g for g in tahoe_set}
    for _, row in hgnc_df.iterrows():
        sym = str(row.get("symbol", "") or "").strip().upper()
        if not sym:
            continue
        target = sym if sym in tahoe_set else None
        if target is None:
            for col in ("prev_symbol", "alias_symbol"):
                for tok in str(row.get(col, "") or "").split("|"):
                    t = tok.strip().strip('"').upper()
                    if t in tahoe_set:
                        target = t
                        break
                if target:
                    break
        if target:
            sym_to_tahoe.setdefault(sym, target)
            ensg = str(row.get("ensembl_gene_id", "") or "").strip().split(".")[0]
            if ensg.startswith("ENSG"):
                ensg_to_tahoe.setdefault(ensg, target)

    g301_path = geo_dir / "GSE301803_Processed_data_files.txt.gz"
    if g301_path.exists():
        g301 = pd.read_csv(g301_path, sep="\t", usecols=["gene_id", "gene_name"], dtype=str)
        for ensg, gname in zip(g301["gene_id"], g301["gene_name"]):
            e = str(ensg).strip().split(".")[0]
            g = str(gname).strip().upper()
            if e.startswith("ENSG") and e not in ensg_to_tahoe and g in sym_to_tahoe:
                ensg_to_tahoe[e] = sym_to_tahoe[g]

    meta_241 = pd.read_csv(geo_dir / "GSE241672_metadata_sample_description.txt.gz", sep="\t")
    cnt_241 = pd.read_csv(geo_dir / "GSE241672_gene_count.txt.gz", sep="\t", low_memory=False)
    mapped = cnt_241["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for cell_line in ("MCF7", "A549"):
        ctrl_ids = meta_241.loc[meta_241["Sample_Description"] == f"0uM_Sulforaphane_{cell_line}", "SampleID"].tolist()
        for dose in ("0.316", "1", "3.16", "10"):
            tr_ids = meta_241.loc[meta_241["Sample_Description"] == f"{dose}uM_Sulforaphane_{cell_line}", "SampleID"].tolist()
            sub = cnt_241[ctrl_ids + tr_ids].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            col_sums = sub.sum(axis=0).replace(0.0, np.nan)
            cpm = sub.div(col_sums, axis=1) * 1e6
            cpm["__gene__"] = mapped.values
            cpm = cpm[cpm["__gene__"].notna()]
            grouped = cpm.groupby("__gene__", sort=False).sum()
            ctrl_m = grouped[ctrl_ids].mean(axis=1)
            tr_m = grouped[tr_ids].mean(axis=1)
            expr = grouped[ctrl_m >= 1.0]
            lfc = np.log2((tr_m.loc[expr.index] + 1.0) / (ctrl_m.loc[expr.index] + 1.0))
            out[(cell_line, dose)] = lfc.to_dict()
    return out


def main() -> None:
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(1)

    mcf7_dir = Path(sys.argv[1])
    geo_dir = Path(sys.argv[2])
    pilot_dir = Path(sys.argv[3])
    phase3_dir = Path(sys.argv[4])
    md_path = Path(sys.argv[5])

    tahoe_genes = [g.upper() for g in json.loads((pilot_dir / "tahoe_genes.json").read_text(encoding="utf-8"))]
    gene_to_idx = {g: i for i, g in enumerate(tahoe_genes)}
    raw_md = json.loads(md_path.read_text(encoding="utf-8"))
    md_upper = {k.upper(): float(v) for k, v in raw_md.items()}
    mean_delta_vec = np.array([md_upper[g] for g in tahoe_genes], dtype=np.float64)

    geo_contrasts = build_gse241672_contrasts(geo_dir, tahoe_genes)

    cg_conds = {
        "MCF7_SFN_Unknown_5uM": load_condition(mcf7_dir / "raw", "MCF7__Unknown__SMI_Sulforaphane_rdkit__5uM"),
        "MCF7_SFN_Unknown_0.5uM": load_condition(mcf7_dir / "raw", "MCF7__Unknown__SMI_Sulforaphane_rdkit__0.5uM"),
        "MCF7_SFN_Named_5uM": load_condition(mcf7_dir / "raw", "MCF7__Sulforaphane__SMI_Sulforaphane_rdkit__5uM"),
        "MCF7_Quercetin_Unknown_5uM": load_condition(mcf7_dir / "raw", "MCF7__Unknown__SMI_Quercetin_rdkit__5uM"),
        "MCF7_Trametinib_Unknown_5uM": load_condition(mcf7_dir / "raw", "MCF7__Unknown__SMI_Trametinib_rdkit__5uM"),
        "A549bulk_SFN_Unknown_5uM": load_condition(mcf7_dir / "raw", "A549bulk__Unknown__SMI_Sulforaphane_rdkit__5uM"),
        "A549tahoe_SFN_Unknown_5uM": load_condition(pilot_dir / "raw", "Unknown__SMI_Sulforaphane_rdkit__5uM"),
        "A549tahoe_SFN_Unknown_0.5uM": load_condition(phase3_dir / "raw", "Unknown__SMI_Sulforaphane_rdkit__0.5uM"),
        "A549tahoe_Quercetin_Unknown_5uM": load_condition(pilot_dir / "raw", "Unknown__SMI_Quercetin_rdkit__5uM"),
        "A549tahoe_Trametinib_Unknown_5uM": load_condition(pilot_dir / "raw", "Unknown__SMI_Trametinib_rdkit__5uM"),
    }

    missing = [k for k, v in cg_conds.items() if v is None]
    if missing:
        raise RuntimeError(f"Missing raw conditions: {missing}")

    # 1. NRF2 & AhR battery summary across MCF7 vs A549 CellGemma conditions
    nrf2_idx = [gene_to_idx[g] for g in NRF2_GENES]
    ahr_idx = [gene_to_idx[g] for g in AHR_GENES]
    print("=== 1. Pathway & Norm Summary (CellGemma MCF7 vs A549 vs Real GSE241672 MCF7 10uM) ===")
    print(
        f"  {'REAL_GEO_GSE241672_MCF7_10uM':34s} | NRF2_mean={np.mean([geo_contrasts[('MCF7', '10')][g] for g in NRF2_GENES]):+.3f} | "
        f"AHR_mean={np.mean([geo_contrasts[('MCF7', '10')][g] for g in AHR_GENES]):+.3f}"
    )
    for name, c in cg_conds.items():
        nrf2_res = float(np.mean(c["res"][nrf2_idx]))
        nrf2_pred = float(np.mean(c["lfc"][nrf2_idx]))
        ahr_res = float(np.mean(c["res"][ahr_idx]))
        print(
            f"  {name:34s} | n={c['n_cells']} | genes={c['mean_genes']:5.1f} | norm={c['norm']:.3f} | "
            f"NRF2_res={nrf2_res:+.4f} (pred={nrf2_pred:+.4f}, top200={c['nrf2_top200_mean']:.2f}/12) | AHR_res={ahr_res:+.4f}"
        )

    # 2. Score against GSE241672 Sulforaphane MCF7 & A549 RNA-seq
    eval_pairs = [
        ("MCF7_SFN_Unknown_0.5uM", "MCF7", "0.316"),
        ("MCF7_SFN_Unknown_0.5uM", "MCF7", "1"),
        ("MCF7_SFN_Unknown_5uM", "MCF7", "3.16"),
        ("MCF7_SFN_Unknown_5uM", "MCF7", "10"),
        ("MCF7_SFN_Named_5uM", "MCF7", "3.16"),
        ("MCF7_SFN_Named_5uM", "MCF7", "10"),
        ("A549bulk_SFN_Unknown_5uM", "A549", "3.16"),
        ("A549bulk_SFN_Unknown_5uM", "A549", "10"),
        ("A549tahoe_SFN_Unknown_5uM", "A549", "10"),
    ]
    rows = []
    print("\n=== 2. External Validation vs GSE241672 Sulforaphane RNA-seq ===")
    hdr = f"{'Condition':28s} | {'GEO Line':8s} | {'Dose':5s} | {'N':5s} | {'r_pred':7s} | {'rho_pr':7s} | {'r_res':7s} | {'r_md':7s} | {'d_r':7s} | {'NRF2_res':8s} | {'top200':6s}"
    print(hdr)
    print("-" * len(hdr))
    for cname, gline, gdose in eval_pairs:
        c = cg_conds[cname]
        geo_d = geo_contrasts[(gline, gdose)]
        common = [g for g in tahoe_genes if g in geo_d and np.isfinite(geo_d[g])]
        idxs = np.array([gene_to_idx[g] for g in common], dtype=np.int64)
        geo_v = np.array([geo_d[g] for g in common], dtype=np.float64)
        pred_v = c["lfc"][idxs]
        res_v = c["res"][idxs]
        md_v = mean_delta_vec[idxs]

        r_pred, rho_pred = corr(geo_v, pred_v)
        r_res, rho_res = corr(geo_v, res_v)
        r_md, _ = corr(geo_v, md_v)
        d_r = r_pred - r_md
        nrf2_res = float(np.mean(c["res"][nrf2_idx]))
        nrf2_pred = float(np.mean(c["lfc"][nrf2_idx]))

        rows.append({
            "condition": cname,
            "geo_cell_line": gline,
            "geo_dose_uM": gdose,
            "n_genes": len(common),
            "r_predicted_lfc": round(r_pred, 4),
            "rho_predicted_lfc": round(rho_pred, 4),
            "r_residual": round(r_res, 4),
            "rho_residual": round(rho_res, 4),
            "r_mean_delta_global": round(r_md, 4),
            "delta_r_pred_minus_md": round(d_r, 4),
            "cg_res_norm": round(c["norm"], 4),
            "cg_nrf2_mean_res": round(nrf2_res, 4),
            "cg_nrf2_mean_pred": round(nrf2_pred, 4),
            "cg_nrf2_top200_hits": round(c["nrf2_top200_mean"], 2),
        })
        print(
            f"{cname:28s} | {gline:8s} | {gdose:5s} | {len(common):5d} | "
            f"{r_pred:+7.3f} | {rho_pred:+7.3f} | {r_res:+7.3f} | {r_md:+7.3f} | {d_r:+7.3f} | "
            f"{nrf2_res:+8.4f} | {c['nrf2_top200_mean']:6.2f}"
        )

    out_csv = mcf7_dir / "mcf7_validation_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 3. Context-conditioning cross-correlations
    print("\n=== 3. Cell-Line Context Sensitivity (MCF7 vs A549 Residuals) ===")
    comparisons = [
        ("MCF7_SFN_Unknown_5uM vs A549tahoe_SFN_Unknown_5uM", "MCF7_SFN_Unknown_5uM", "A549tahoe_SFN_Unknown_5uM"),
        ("MCF7_SFN_Unknown_5uM vs A549bulk_SFN_Unknown_5uM", "MCF7_SFN_Unknown_5uM", "A549bulk_SFN_Unknown_5uM"),
        ("MCF7_SFN_Unknown_0.5uM vs A549tahoe_SFN_Unknown_0.5uM", "MCF7_SFN_Unknown_0.5uM", "A549tahoe_SFN_Unknown_0.5uM"),
        ("MCF7_SFN_Unknown_5uM vs MCF7_SFN_Named_5uM", "MCF7_SFN_Unknown_5uM", "MCF7_SFN_Named_5uM"),
        ("MCF7_Quercetin_Unknown_5uM vs A549tahoe_Quercetin_Unknown_5uM", "MCF7_Quercetin_Unknown_5uM", "A549tahoe_Quercetin_Unknown_5uM"),
        ("MCF7_Trametinib_Unknown_5uM vs A549tahoe_Trametinib_Unknown_5uM", "MCF7_Trametinib_Unknown_5uM", "A549tahoe_Trametinib_Unknown_5uM"),
    ]
    for label, a_k, b_k in comparisons:
        r_val, rho_val = corr(cg_conds[a_k]["res"], cg_conds[b_k]["res"])
        print(f"  {label:64s}: res_r={r_val:+.3f}, res_rho={rho_val:+.3f}")

    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
