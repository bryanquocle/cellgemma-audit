"""Stage 8 External Validation against locked human in-vitro GEO RNA-seq contrasts.

Implements PREREGISTRATION.md Amendment 5 (locked 2026-12-03 before downloading
any expression matrices):
  - Quercetin: GSE351741 (HCE, 0.1 uM), GSE282022 (HCCLM3, 50 uM)
  - EGCG:      GSE305867 (MDA686TU, 40 uM; + bonus Resveratrol 15 uM),
               GSE256433 (MM.1S, 40 uM), GSE301803 (primary EpSCs, 2 uM, flagged)
  - Sulforaphane: GSE241672 (A549 exact match & MCF7 comparator across
               0.01, 0.0316, 0.1, 0.316, 1, 3.16, 10 uM),
               GSE280446 (MDA-MB-231, 1 uM)

All raw-count contrasts compute library-size CPM and filter to expressed genes
(mean_ctrl_CPM >= 1.0) intersected with CellGemma's 19,720-gene universe:
  geo_lfc = log2((mean_treated_CPM + 1.0) / (mean_ctrl_CPM + 1.0))

Writes:
  - out/geo/stage8_external_validation.csv
  - out/geo/stage8_pathway_geo_vs_cg.csv

Usage:
  python -I scripts/13_run_stage8_geo.py data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json out/geo
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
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
import requests

NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]
AHR_GENES = ["CYP1A1", "CYP1B1", "TIPARP", "NQO1"]

_CELL_REF_RE = re.compile(r"^([A-Za-z]+)")


def _col_idx(ref: str) -> int:
    m = _CELL_REF_RE.match(ref)
    if not m:
        return -1
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_sheet(path: Path, sheet_name: str | None = None) -> pd.DataFrame:
    """Read an .xlsx worksheet using Python stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        ns_m = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        sheets = [
            (s.attrib.get("name"), s.attrib.get(rel_attr))
            for s in wb.findall(".//m:sheet", ns_m)
        ]
        if sheet_name is None:
            target_name, rid = sheets[0]
        else:
            matches = [(n, r) for n, r in sheets if n == sheet_name]
            if not matches:
                raise KeyError(f"Sheet {sheet_name!r} not found in {path}: {[n for n, _ in sheets]}")
            target_name, rid = matches[0]

        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target = rmap[rid].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target

        sst: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            with z.open("xl/sharedStrings.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}si"):
                        sst.append("".join(t.text or "" for t in elem.iter() if t.tag.endswith("}t")))
                        elem.clear()

        rows_dict: list[dict[int, str]] = []
        max_col = 0
        with z.open(target) as sf:
            for _, elem in ET.iterparse(sf, events=("end",)):
                if elem.tag.endswith("}row"):
                    row_vals: dict[int, str] = {}
                    fallback_c = 0
                    for c in elem:
                        ref = c.attrib.get("r", "")
                        ci = _col_idx(ref) if ref else fallback_c
                        fallback_c = ci + 1
                        if ci > max_col:
                            max_col = ci
                        t = c.attrib.get("t")
                        v_el = None
                        is_el = None
                        for ch in c:
                            if ch.tag.endswith("}v"):
                                v_el = ch
                            elif ch.tag.endswith("}is"):
                                is_el = ch
                        val = ""
                        if t == "s" and v_el is not None and v_el.text is not None:
                            val = sst[int(v_el.text)]
                        elif t == "inlineStr" and is_el is not None:
                            val = "".join(x.text or "" for x in is_el.iter() if x.tag.endswith("}t"))
                        elif v_el is not None and v_el.text is not None:
                            val = v_el.text
                        row_vals[ci] = val
                    rows_dict.append(row_vals)
                    elem.clear()

    if not rows_dict:
        return pd.DataFrame()
    ncols = max_col + 1
    header = [rows_dict[0].get(i, f"col_{i}") for i in range(ncols)]
    data = [[r.get(i, "") for i in range(ncols)] for r in rows_dict[1:]]
    return pd.DataFrame(data, columns=header)


def ensure_file(geo_dir: Path, url: str, fname: str) -> Path:
    out = geo_dir / fname
    if out.exists() and out.stat().st_size > 0:
        return out
    print(f"Downloading {fname} ...")
    r = requests.get(url, stream=True, timeout=180)
    r.raise_for_status()
    with open(out, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    return out


def build_gene_mapper(geo_dir: Path, tahoe_genes: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Return (ensg_to_tahoe, symbol_to_tahoe) maps covering HGNC canonical, prev, alias symbols."""
    tahoe_set = {g.upper() for g in tahoe_genes}
    sym_to_tahoe: dict[str, str] = {g: g for g in tahoe_set}
    ensg_to_tahoe: dict[str, str] = {}

    hgnc_path = ensure_file(
        geo_dir,
        "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
        "hgnc_complete_set.txt",
    )
    hgnc_df = pd.read_csv(hgnc_path, sep="\t", dtype=str, low_memory=False)
    for _, row in hgnc_df.iterrows():
        sym = str(row.get("symbol", "") or "").strip().upper()
        if not sym:
            continue
        target = sym if sym in tahoe_set else None
        if target is None:
            for col in ("prev_symbol", "alias_symbol"):
                raw = str(row.get(col, "") or "")
                for tok in raw.split("|"):
                    t = tok.strip().strip('"').upper()
                    if t in tahoe_set:
                        target = t
                        break
                if target:
                    break
        if target:
            sym_to_tahoe.setdefault(sym, target)
            for col in ("prev_symbol", "alias_symbol"):
                raw = str(row.get(col, "") or "")
                for tok in raw.split("|"):
                    t = tok.strip().strip('"').upper()
                    if t:
                        sym_to_tahoe.setdefault(t, target)
            ensg = str(row.get("ensembl_gene_id", "") or "").strip().split(".")[0]
            if ensg.startswith("ENSG"):
                ensg_to_tahoe.setdefault(ensg, target)

    # Augment ENSG -> symbol from local GEO annotation columns if not in HGNC
    g301 = pd.read_csv(
        geo_dir / "GSE301803_Processed_data_files.txt.gz",
        sep="\t", usecols=["gene_id", "gene_name"], dtype=str,
    )
    for ensg, gname in zip(g301["gene_id"], g301["gene_name"]):
        e = str(ensg).strip().split(".")[0]
        g = str(gname).strip().upper()
        if e.startswith("ENSG") and e not in ensg_to_tahoe and g in sym_to_tahoe:
            ensg_to_tahoe[e] = sym_to_tahoe[g]

    return ensg_to_tahoe, sym_to_tahoe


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
    pr = float(np.corrcoef(a, b)[0, 1])
    sr = float(np.corrcoef(ranks(a), ranks(b))[0, 1])
    return pr, sr


def load_cg_vector(
    pilot_dir: Path,
    phase3_dir: Path,
    drug_slug: str,
    dose_str: str,
) -> dict | None:
    """Load mean CellGemma Unknown vector for (drug_slug, dose_str). Prefer phase3 for 0.01/0.05/0.5, pilot for 5."""
    cid = f"Unknown__SMI_{drug_slug}_rdkit__{dose_str}uM"
    search_dirs = [pilot_dir / "raw", phase3_dir / "raw"] if dose_str == "5" else [phase3_dir / "raw", pilot_dir / "raw"]
    for raw_dir in search_dirs:
        metas = sorted(
            p for p in raw_dir.glob(f"{cid}__cell*.json")
            if "__draw" not in p.name
        )
        if not metas:
            continue
        res_list, lfc_list = [], []
        for mp in metas:
            np_p = mp.with_suffix(".npz")
            if np_p.exists():
                arr = np.load(np_p)
                res_list.append(arr["residual_vec"].astype(np.float64))
                lfc_list.append(arr["predicted_lfc"].astype(np.float64))
        if res_list:
            return {
                "n_cells": len(res_list),
                "source": raw_dir.parent.name,
                "res": np.mean(res_list, axis=0),
                "lfc": np.mean(lfc_list, axis=0),
            }
    return None


def cpm_contrast_from_counts(
    df_counts: pd.DataFrame,
    mapped_genes: pd.Series,
    ctrl_cols: list[str],
    tr_cols: list[str],
    min_ctrl_cpm: float = 1.0,
) -> dict[str, float]:
    """Sum counts by mapped Tahoe symbol, convert each sample to CPM, filter expressed, return {gene: log2FC}."""
    sub = df_counts[ctrl_cols + tr_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    col_sums = sub.sum(axis=0).replace(0.0, np.nan)
    cpm = sub.div(col_sums, axis=1) * 1e6
    cpm["__gene__"] = mapped_genes.values
    cpm = cpm[cpm["__gene__"].notna()]
    grouped = cpm.groupby("__gene__", sort=False).sum()
    ctrl_mean = grouped[ctrl_cols].mean(axis=1)
    tr_mean = grouped[tr_cols].mean(axis=1)
    expressed = grouped[ctrl_mean >= min_ctrl_cpm]
    lfc = np.log2((tr_mean.loc[expressed.index] + 1.0) / (ctrl_mean.loc[expressed.index] + 1.0))
    return lfc.to_dict()


def main() -> None:
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(1)

    geo_dir = Path(sys.argv[1])
    pilot_dir = Path(sys.argv[2])
    phase3_dir = Path(sys.argv[3])
    md_path = Path(sys.argv[4])
    out_dir = Path(sys.argv[5])
    out_dir.mkdir(parents=True, exist_ok=True)

    tahoe_genes = [g.upper() for g in json.loads((pilot_dir / "tahoe_genes.json").read_text(encoding="utf-8"))]
    gene_to_idx = {g: i for i, g in enumerate(tahoe_genes)}

    raw_md = json.loads(md_path.read_text(encoding="utf-8"))
    md_upper = {k.upper(): float(v) for k, v in raw_md.items()}
    mean_delta_vec = np.array([md_upper[g] for g in tahoe_genes], dtype=np.float64)

    ensg_to_tahoe, sym_to_tahoe = build_gene_mapper(geo_dir, tahoe_genes)
    print(f"Mapper ready: {len(ensg_to_tahoe)} ENSG->Tahoe, {len(sym_to_tahoe)} symbols->Tahoe (universe={len(tahoe_genes)})")

    contrasts: list[dict] = []

    # ------------------------------------------------------------------
    # 1. GSE351741: Quercetin 100 nM (0.1 uM) in HCE (n=2+2)
    # ------------------------------------------------------------------
    g351 = read_xlsx_sheet(geo_dir / "GSE351741_gene_counts.xlsx", "Sheet1")
    mapped_351 = g351["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    missing_351 = mapped_351.isna() & g351["gene_name"].notna()
    mapped_351.loc[missing_351] = g351.loc[missing_351, "gene_name"].astype(str).str.upper().map(sym_to_tahoe)
    lfc_351 = cpm_contrast_from_counts(
        g351, mapped_351,
        ["HCE_CTRL_R1", "HCE_CTRL_R2"],
        ["HCE_Quic_R1", "HCE_Quic_R2"],
    )
    # Quick sign sanity check vs GSE351741_Deseq_results.xlsx
    g351_de = read_xlsx_sheet(geo_dir / "GSE351741_Deseq_results.xlsx", "Control vs Quercetin (Q)")
    de_map_351 = g351_de["gene"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    de_s = pd.Series(pd.to_numeric(g351_de["log2FoldChange"], errors="coerce").values, index=de_map_351).dropna()
    de_s = de_s.groupby(level=0).mean()
    shared_351 = sorted(set(lfc_351) & set(de_s.index))
    sign_r = float(np.corrcoef([lfc_351[g] for g in shared_351], [de_s[g] for g in shared_351])[0, 1])
    print(f"GSE351741 Quercetin CPM vs DESeq2 'Control vs Quercetin (Q)' sign check r = {sign_r:+.3f} (n={len(shared_351)})")
    contrasts.append({
        "gse": "GSE351741", "compound": "Quercetin", "cell_line": "HCE", "cell_type": "immortalized_corneal",
        "geo_dose_uM": "0.1", "n_ctrl": 2, "n_tr": 2, "cg_drug": "Quercetin", "cg_dose_uM": "0.05",
        "is_primary_match": True, "lfc": lfc_351,
    })

    # ------------------------------------------------------------------
    # 2. GSE282022: Quercetin 50 uM (L1..L3 vs C1..C3) in HCCLM3 (n=3+3)
    # ------------------------------------------------------------------
    with gzip.open(geo_dir / "GSE282022_core_table_gene.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        hdr_282 = f.readline().rstrip("\n").split("\t")
    # Handle duplicate 'gene_symbol' column cleanly by positional rename
    seen_c: dict[str, int] = {}
    uniq_cols = []
    for col in hdr_282:
        k = seen_c.get(col, 0)
        seen_c[col] = k + 1
        uniq_cols.append(col if k == 0 else f"{col}__dup{k}")
    use_cols_282 = ["gene_symbol", "read_count_C1", "read_count_C2", "read_count_C3",
                    "read_count_L1", "read_count_L2", "read_count_L3"]
    g282 = pd.read_csv(
        geo_dir / "GSE282022_core_table_gene.txt.gz",
        sep="\t", names=uniq_cols, header=0,
        usecols=use_cols_282, low_memory=False,
    )
    mapped_282 = g282["gene_symbol"].astype(str).str.strip().str.upper().map(sym_to_tahoe)
    lfc_282 = cpm_contrast_from_counts(
        g282, mapped_282,
        ["read_count_C1", "read_count_C2", "read_count_C3"],
        ["read_count_L1", "read_count_L2", "read_count_L3"],
    )
    contrasts.append({
        "gse": "GSE282022", "compound": "Quercetin", "cell_line": "HCCLM3", "cell_type": "hepatocellular_carcinoma",
        "geo_dose_uM": "50", "n_ctrl": 3, "n_tr": 3, "cg_drug": "Quercetin", "cg_dose_uM": "5",
        "is_primary_match": True, "lfc": lfc_282,
    })

    # ------------------------------------------------------------------
    # 3. GSE305867: EGCG 40 uM & bonus Resveratrol 15 uM in MDA686TU (n=6+6)
    # ------------------------------------------------------------------
    g305 = pd.read_csv(geo_dir / "GSE305867_raw_counts.csv.gz")
    id_col_305 = g305.columns[0]
    mapped_305 = g305[id_col_305].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    nt_cols = [f"NT-{i}" for i in range(1, 7)]
    contrasts.append({
        "gse": "GSE305867", "compound": "EGCG", "cell_line": "MDA686TU", "cell_type": "HNSCC",
        "geo_dose_uM": "40", "n_ctrl": 6, "n_tr": 6, "cg_drug": "EGCG", "cg_dose_uM": "5",
        "is_primary_match": True,
        "lfc": cpm_contrast_from_counts(g305, mapped_305, nt_cols, [f"EGCG{i}" for i in range(1, 7)]),
    })
    contrasts.append({
        "gse": "GSE305867", "compound": "Resveratrol_bonus", "cell_line": "MDA686TU", "cell_type": "HNSCC",
        "geo_dose_uM": "15", "n_ctrl": 6, "n_tr": 6, "cg_drug": "Resveratrol", "cg_dose_uM": "5",
        "is_primary_match": False,
        "lfc": cpm_contrast_from_counts(g305, mapped_305, nt_cols, [f"Resveratrol{i}" for i in range(1, 7)]),
    })

    # ------------------------------------------------------------------
    # 4. GSE256433: EGCG 40 uM in MM.1S (n=3+3)
    # ------------------------------------------------------------------
    g256 = pd.read_csv(geo_dir / "GSE256433_Raw_gene_counts_matrix.txt.gz", sep="\t")
    mapped_256 = g256["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    contrasts.append({
        "gse": "GSE256433", "compound": "EGCG", "cell_line": "MM.1S", "cell_type": "multiple_myeloma",
        "geo_dose_uM": "40", "n_ctrl": 3, "n_tr": 3, "cg_drug": "EGCG", "cg_dose_uM": "5",
        "is_primary_match": True,
        "lfc": cpm_contrast_from_counts(
            g256, mapped_256,
            ["NC1_count", "NC2_count", "NC3_count"],
            ["MM1S_40um_1_count", "MM1S_40um_2_count", "MM1S_40um_3_count"],
        ),
    })

    # ------------------------------------------------------------------
    # 5. GSE301803: EGCG 2 uM in primary EpSCs (flagged secondary, n=3+3)
    # ------------------------------------------------------------------
    g301 = pd.read_csv(geo_dir / "GSE301803_Processed_data_files.txt.gz", sep="\t", low_memory=False)
    mapped_301 = g301["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    miss_301 = mapped_301.isna() & g301["gene_name"].notna()
    mapped_301.loc[miss_301] = g301.loc[miss_301, "gene_name"].astype(str).str.upper().map(sym_to_tahoe)
    lfc_301 = cpm_contrast_from_counts(
        g301, mapped_301,
        ["NC_1", "NC_2", "NC_3"],
        ["EGCG_1", "EGCG_2", "EGCG_3"],
    )
    contrasts.append({
        "gse": "GSE301803", "compound": "EGCG", "cell_line": "EpSCs_primary", "cell_type": "primary_epidermal_stem_cells",
        "geo_dose_uM": "2", "n_ctrl": 3, "n_tr": 3, "cg_drug": "EGCG", "cg_dose_uM": "5",
        "is_primary_match": False, "lfc": lfc_301,
    })

    # ------------------------------------------------------------------
    # 6. GSE241672: Sulforaphane dose-response in A549 (exact line) & MCF7
    # ------------------------------------------------------------------
    meta_241 = pd.read_csv(geo_dir / "GSE241672_metadata_sample_description.txt.gz", sep="\t")
    cnt_241 = pd.read_csv(geo_dir / "GSE241672_gene_count.txt.gz", sep="\t")
    mapped_241 = cnt_241["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)

    dose_map_241 = [
        ("0.01uM", "0.01", "0.01"),
        ("0.0316uM", "0.0316", "0.05"),
        ("0.1uM", "0.1", "0.05"),
        ("0.316uM", "0.316", "0.5"),
        ("1uM", "1", "0.5"),
        ("3.16uM", "3.16", "5"),
        ("10uM", "10", "5"),
    ]
    for cell_line, ctype in [("A549", "exact_A549_KEAP1_mut"), ("MCF7", "breast_KEAP1_wt")]:
        ctrl_ids = meta_241.loc[meta_241["Sample_Description"] == f"0uM_Sulforaphane_{cell_line}", "SampleID"].tolist()
        for raw_d, dose_uM, cg_d in dose_map_241:
            tr_ids = meta_241.loc[meta_241["Sample_Description"] == f"{raw_d}_Sulforaphane_{cell_line}", "SampleID"].tolist()
            contrasts.append({
                "gse": "GSE241672", "compound": "Sulforaphane", "cell_line": cell_line, "cell_type": ctype,
                "geo_dose_uM": dose_uM, "n_ctrl": len(ctrl_ids), "n_tr": len(tr_ids),
                "cg_drug": "Sulforaphane", "cg_dose_uM": cg_d,
                "is_primary_match": True,
                "lfc": cpm_contrast_from_counts(cnt_241, mapped_241, ctrl_ids, tr_ids),
            })

    # ------------------------------------------------------------------
    # 7. GSE280446: Sulforaphane 1 uM in MDA-MB-231 (n=3+3)
    # ------------------------------------------------------------------
    g280 = read_xlsx_sheet(geo_dir / "GSE280446_gene_expression_and_annotation_information.xlsx", "all_compare")
    mapped_280 = g280["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    miss_280 = mapped_280.isna() & g280["gene_name"].notna()
    mapped_280.loc[miss_280] = g280.loc[miss_280, "gene_name"].astype(str).str.upper().map(sym_to_tahoe)
    lfc_280 = cpm_contrast_from_counts(
        g280, mapped_280,
        ["S_2_C1_count", "S_2_C2_count", "S_2_C3_count"],
        ["S_2_S1_count", "S_2_S2_count", "S_2_S3_count"],
    )
    contrasts.append({
        "gse": "GSE280446", "compound": "Sulforaphane", "cell_line": "MDA-MB-231", "cell_type": "triple_neg_breast",
        "geo_dose_uM": "1", "n_ctrl": 3, "n_tr": 3, "cg_drug": "Sulforaphane", "cg_dose_uM": "0.5",
        "is_primary_match": True, "lfc": lfc_280,
    })

    # ------------------------------------------------------------------
    # Score all contrasts against CellGemma & mean_delta_global
    # ------------------------------------------------------------------
    cg_cache: dict[tuple[str, str], dict | None] = {}
    val_rows = []
    pw_rows = []

    print("\n=== Stage 8 External GEO Validation Results ===")
    hdr = f"{'GSE':9s} | {'Compound':17s} | {'CellLine':13s} | {'Dose':6s} | {'CG':17s} | {'N':5s} | {'r_pred':7s} | {'rho_pr':7s} | {'r_res':7s} | {'r_md':7s} | {'d_r':7s}"
    print(hdr)
    print("-" * len(hdr))

    for c in contrasts:
        key = (c["cg_drug"], c["cg_dose_uM"])
        if key not in cg_cache:
            cg_cache[key] = load_cg_vector(pilot_dir, phase3_dir, *key)
        cg = cg_cache[key]
        if cg is None:
            print(f"MISSING CellGemma vector for {key}")
            continue

        common = [g for g in tahoe_genes if g in c["lfc"] and np.isfinite(c["lfc"][g])]
        idxs = np.array([gene_to_idx[g] for g in common], dtype=np.int64)
        geo_v = np.array([c["lfc"][g] for g in common], dtype=np.float64)
        pred_v = cg["lfc"][idxs]
        res_v = cg["res"][idxs]
        md_v = mean_delta_vec[idxs]

        r_pred, rho_pred = corr(geo_v, pred_v)
        r_res, rho_res = corr(geo_v, res_v)
        r_md, rho_md = corr(geo_v, md_v)
        delta_r = r_pred - r_md

        # Top up/down expressed in GEO
        ranked_geo = sorted(common, key=lambda g: c["lfc"][g], reverse=True)
        top_up_geo = " ".join(ranked_geo[:6])
        top_dn_geo = " ".join(ranked_geo[-6:][::-1])

        val_rows.append({
            "gse": c["gse"],
            "compound": c["compound"],
            "cell_line": c["cell_line"],
            "cell_type": c["cell_type"],
            "geo_dose_uM": c["geo_dose_uM"],
            "n_ctrl": c["n_ctrl"],
            "n_tr": c["n_tr"],
            "cg_drug": c["cg_drug"],
            "cg_dose_uM": c["cg_dose_uM"],
            "cg_source": cg["source"],
            "cg_n_cells": cg["n_cells"],
            "is_primary_match": c["is_primary_match"],
            "n_genes": len(common),
            "r_predicted_lfc": round(r_pred, 4),
            "rho_predicted_lfc": round(rho_pred, 4),
            "r_residual": round(r_res, 4),
            "rho_residual": round(rho_res, 4),
            "r_mean_delta_global": round(r_md, 4),
            "rho_mean_delta_global": round(rho_md, 4),
            "delta_r_pred_minus_md": round(delta_r, 4),
            "top_up_geo": top_up_geo,
            "top_dn_geo": top_dn_geo,
        })

        print(
            f"{c['gse']:9s} | {c['compound']:17s} | {c['cell_line']:13s} | {c['geo_dose_uM']:6s} | "
            f"{c['cg_drug'][:11]}@{c['cg_dose_uM']:4s} | {len(common):5d} | "
            f"{r_pred:+7.3f} | {rho_pred:+7.3f} | {r_res:+7.3f} | {r_md:+7.3f} | {delta_r:+7.3f}"
        )

        # Pathway breakdown (NRF2 & AhR in GEO vs CellGemma)
        for pw_name, g_list in [("NRF2_12", NRF2_GENES), ("AHR_4", AHR_GENES)]:
            geo_vals = [c["lfc"][g] for g in g_list if g in c["lfc"] and np.isfinite(c["lfc"][g])]
            cg_res_vals = [float(cg["res"][gene_to_idx[g]]) for g in g_list if g in gene_to_idx]
            cg_lfc_vals = [float(cg["lfc"][gene_to_idx[g]]) for g in g_list if g in gene_to_idx]
            per_gene = "; ".join(
                f"{g}:{c['lfc'][g]:+.2f}" if g in c["lfc"] else f"{g}:NA"
                for g in g_list
            )
            pw_rows.append({
                "gse": c["gse"],
                "compound": c["compound"],
                "cell_line": c["cell_line"],
                "geo_dose_uM": c["geo_dose_uM"],
                "cg_dose_uM": c["cg_dose_uM"],
                "pathway": pw_name,
                "n_geo_expressed": len(geo_vals),
                "geo_mean_lfc": round(float(np.mean(geo_vals)), 4) if geo_vals else float("nan"),
                "geo_median_lfc": round(float(np.median(geo_vals)), 4) if geo_vals else float("nan"),
                "cg_mean_res": round(float(np.mean(cg_res_vals)), 4),
                "cg_mean_pred_lfc": round(float(np.mean(cg_lfc_vals)), 4),
                "geo_gene_lfcs": per_gene,
            })

    # Write CSVs
    with open(out_dir / "stage8_external_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0].keys()))
        w.writeheader()
        w.writerows(val_rows)

    with open(out_dir / "stage8_pathway_geo_vs_cg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pw_rows[0].keys()))
        w.writeheader()
        w.writerows(pw_rows)

    print("\n=== NRF2 (12-gene) & AhR (4-gene) Real-World GEO vs CellGemma ===")
    for r in pw_rows:
        print(
            f"  {r['gse']:9s} {r['compound']:12s} {r['cell_line']:13s} @{r['geo_dose_uM']:6s} | "
            f"{r['pathway']:7s} | GEO mean={r['geo_mean_lfc']:+.3f} (n={r['n_geo_expressed']}) | "
            f"CG res={r['cg_mean_res']:+.3f}, pred={r['cg_mean_pred_lfc']:+.3f}"
        )

    # Extra sanity comparison: GSE241672 A549 vs MCF7 correlation with each other at 10 uM
    a549_10 = next(c["lfc"] for c in contrasts if c["gse"] == "GSE241672" and c["cell_line"] == "A549" and c["geo_dose_uM"] == "10")
    mcf7_10 = next(c["lfc"] for c in contrasts if c["gse"] == "GSE241672" and c["cell_line"] == "MCF7" and c["geo_dose_uM"] == "10")
    sh = [g for g in tahoe_genes if g in a549_10 and g in mcf7_10]
    r_am, rho_am = corr(np.array([a549_10[g] for g in sh]), np.array([mcf7_10[g] for g in sh]))
    print(f"\nGSE241672 real-world Sulforaphane 10 uM A549 vs MCF7 cross-line agreement: r={r_am:+.3f}, rho={rho_am:+.3f} (n={len(sh)})")
    for g in ["NQO1", "HMOX1", "GCLM", "SLC7A11", "AKR1C1", "SRXN1", "TXNRD1"]:
        print(f"  {g:8s}: A549_10uM={a549_10.get(g, float('nan')):+.3f} | MCF7_10uM={mcf7_10.get(g, float('nan')):+.3f}")

    print(f"\nWrote {out_dir / 'stage8_external_validation.csv'} and {out_dir / 'stage8_pathway_geo_vs_cg.csv'}")


if __name__ == "__main__":
    main()
