"""MCF7 (KEAP1-wildtype) Follow-Up Sweep for CellGemma (PREREGISTRATION.md Amendment 6).

Tests whether switching CellGemma's input control cells from KEAP1-mutant A549
to KEAP1-wildtype MCF7 (extracted from GSE241672 vehicle controls normalized onto
Tahoe's exact log1p scale: sum(expm1(expr)) == 1543.0) recovers Sulforaphane's
+2.494 log2FC NRF2 signal or transcriptome-wide correlation.

Two modes:
  1. Prep controls locally (Zero GPU, reads data/geo/GSE241672_* & hgnc):
       python -I scripts/14_mcf7_sweep.py --prep-controls --out out/mcf7

  2. Dry-run locally OR run 20 GPU generations on rented RTX 4090 pod:
       python -I scripts/14_mcf7_sweep.py --dry-run --controls out/mcf7/mcf7_controls.json --out out/mcf7
       python scripts/14_mcf7_sweep.py --controls mcf7_controls.json --out out/mcf7
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    _conda_dll = os.path.join(sys.base_prefix, "Library", "bin")
    if os.path.isdir(_conda_dll):
        os.add_dll_directory(_conda_dll)
        os.environ["PATH"] = _conda_dll + os.pathsep + os.environ.get("PATH", "")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

MODEL_ID = "google/cellgemma-e4b"
TAHOE_NORM_SCALE = 1543.0  # Verified empirically across CellGemma controls_sample.json["tahoe"]["cells"][0..3]

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

SMILES = {
    "Sulforaphane": "CS(=O)CCCCN=C=S",
    "Quercetin": "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O",
    "Trametinib": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
}

NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]
MCF7_MARKERS = ["ESR1", "GATA3", "FOXA1", "KRT8", "KRT18", "TFF1"]


def rdkit_canonical(smi: str) -> str:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smi}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def prep_controls(geo_dir: Path, genes_path: Path, out_dir: Path) -> Path:
    """Build out/mcf7/mcf7_controls.json from GSE241672 vehicle controls matched to Tahoe's 19,720 genes."""
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    tahoe_genes = [g.upper() for g in json.loads(genes_path.read_text(encoding="utf-8"))]
    tahoe_set = set(tahoe_genes)

    # Build ENSG -> Tahoe symbol map using HGNC (augmented by GSE301803 if present)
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

    meta_df = pd.read_csv(geo_dir / "GSE241672_metadata_sample_description.txt.gz", sep="\t")
    mcf7_ids = sorted(meta_df.loc[meta_df["Sample_Description"] == "0uM_Sulforaphane_MCF7", "SampleID"].tolist())
    a549_ids = sorted(meta_df.loc[meta_df["Sample_Description"] == "0uM_Sulforaphane_A549", "SampleID"].tolist())[:2]
    selected = [(sid, "MCF7", "0uM_Sulforaphane_MCF7") for sid in mcf7_ids] + [
        (sid, "A549bulk", "0uM_Sulforaphane_A549") for sid in a549_ids
    ]
    sample_cols = [s[0] for s in selected]

    cnt_df = pd.read_csv(
        geo_dir / "GSE241672_gene_count.txt.gz",
        sep="\t",
        usecols=["gene_id"] + sample_cols,
    )
    cnt_df["__gene__"] = cnt_df["gene_id"].astype(str).str.split(".").str[0].map(ensg_to_tahoe)
    cnt_df = cnt_df[cnt_df["__gene__"].notna()]
    grouped = cnt_df.groupby("__gene__", sort=False)[sample_cols].sum()
    aligned = grouped.reindex(tahoe_genes, fill_value=0.0)

    cells = []
    gene_to_idx = {g: i for i, g in enumerate(tahoe_genes)}
    print("=== GSE241672 Control Construction Sanity Check ===")
    for ci, (sid, cline, desc) in enumerate(selected):
        raw_vec = aligned[sid].to_numpy(dtype=np.float64)
        total = float(raw_vec.sum())
        if total <= 0:
            raise RuntimeError(f"Zero total counts for {sid}")
        norm_vec = raw_vec * (TAHOE_NORM_SCALE / total)
        expr_vec = np.log1p(norm_vec).astype(np.float32)

        order = [tahoe_genes[j] for j in np.argsort(expr_vec)[::-1] if expr_vec[j] > 0]
        top1000 = order[:1000]
        top1000_rank = {g: r + 1 for r, g in enumerate(top1000)}
        marker_hits = {m: top1000_rank.get(m, None) for m in MCF7_MARKERS}
        nrf2_vals = [float(expr_vec[gene_to_idx[g]]) for g in NRF2_GENES]
        print(
            f"  cell{ci:02d} ({cline:8s} {sid}): nnz={int((expr_vec > 0).sum())}, "
            f"max={expr_vec.max():.4f}, sum(expm1)={float(np.sum(np.expm1(expr_vec))):.4f}, "
            f"NRF2_mean={np.mean(nrf2_vals):.4f}"
        )
        print(f"    top15: {' '.join(order[:15])}")
        print(f"    MCF7 markers in top-1000 ranks: {marker_hits}")

        cells.append({
            "cell_idx": ci,
            "cell_id": f"GSE241672_{cline}_{sid}",
            "cell_line": cline,
            "sample_id": sid,
            "sample_description": desc,
            "expression": [round(float(v), 6) for v in expr_vec],
        })

    out_path = out_dir / "mcf7_controls.json"
    payload = {
        "source": "GSE241672 0uM_Sulforaphane vehicle controls",
        "norm_scale": TAHOE_NORM_SCALE,
        "genes": tahoe_genes,
        "cells": cells,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {len(cells)} controls to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def build_jobs(controls: dict) -> list[dict]:
    """Build the 20 Amendment-6 verification jobs."""
    mcf7_indices = [c["cell_idx"] for c in controls["cells"] if c["cell_line"] == "MCF7"]
    a549_indices = [c["cell_idx"] for c in controls["cells"] if c["cell_line"] == "A549bulk"]
    assert len(mcf7_indices) == 4 and len(a549_indices) == 2

    specs = [
        ("MCF7", "Unknown", "Sulforaphane", 5.0, mcf7_indices),
        ("MCF7", "Unknown", "Sulforaphane", 0.5, mcf7_indices),
        ("MCF7", "Sulforaphane", "Sulforaphane", 5.0, mcf7_indices),
        ("MCF7", "Unknown", "Quercetin", 5.0, mcf7_indices),
        ("MCF7", "Unknown", "Trametinib", 5.0, mcf7_indices[:2]),
        ("A549bulk", "Unknown", "Sulforaphane", 5.0, a549_indices),
    ]

    jobs: list[dict] = []
    for cl_tag, prompt_name, comp, conc, cell_indices in specs:
        smi = rdkit_canonical(SMILES[comp])
        cid = f"{cl_tag}__{slug(prompt_name)}__SMI_{slug(comp)}_rdkit__{conc:g}uM"
        pert = f"Drug name: {prompt_name}\nDrug SMILES: {smi}\nConcentration: {conc:g} uM"
        for ci in cell_indices:
            cinfo = controls["cells"][ci]
            jobs.append({
                "cell_line_tag": cl_tag,
                "condition_id": cid,
                "prompt_drug_name": prompt_name,
                "smiles_compound": comp,
                "smiles": smi,
                "concentration_um": f"{conc:g}",
                "cell_idx": ci,
                "cell_id": cinfo["cell_id"],
                "filename_stem": f"{cid}__cell{ci:02d}",
                "perturbation_text": pert,
            })
    assert len(jobs) == 20, f"Expected 20 jobs, got {len(jobs)}"
    return jobs


def write_manifest(jobs: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "mcf7_manifest.csv"
    cols = [
        "cell_line_tag", "condition_id", "prompt_drug_name", "smiles_compound",
        "smiles", "concentration_um", "cell_idx", "cell_id", "filename_stem",
    ]
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for j in jobs:
            w.writerow({k: j[k] for k in cols})
    print(f"Wrote {len(jobs)} jobs to {mpath}")


def run_gpu(jobs: list[dict], controls: dict, out_dir: Path, temperature: float, max_new_tokens: int) -> None:
    import numpy as np
    import safetensors.torch
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers: list[nn.Module] = [self.bn0]
            d = input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
            eps = 1e-6
            ctrl = control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    def load_hf_json(filename: str):
        with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
            return json.load(f)

    def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
        up, down, seen = [], [], set()
        for tok in text.split():
            if len(tok) < 2 or tok[0] not in ("+", "-"):
                continue
            g = tok[1:].upper()
            if g in gene_to_idx and g not in seen:
                seen.add(g)
                (up if tok[0] == "+" else down).append(g)
        return up, down

    def reconstruct(text: str, gene_to_idx: dict[str, int], ctrl_expr: np.ndarray,
                    baseline: np.ndarray, decoder: nn.Module):
        up, down = parse_genes(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline, dtype=np.float32)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        predicted_expr = baseline + residual_vec
        predicted_lfc = predicted_expr - ctrl_expr
        return up, down, residual_vec, predicted_expr, predicted_lfc

    print(f"Loading {MODEL_ID} (bf16) and Tahoe ExpressionDecoder...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16
    ).eval()

    genes = [g.upper() for g in controls["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    dec_cfg = load_hf_json("decoders/tahoe/config.json")
    decoder = ExpressionDecoder(dec_cfg["input_dim"], dec_cfg["hidden_dims"])
    dec_weights = hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(dec_weights))
    decoder.eval()

    raw_md = load_hf_json("decoders/tahoe/mean_delta_global.json")
    mean_deltas = {k.upper(): float(v) for k, v in raw_md.items()}
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tahoe_genes.json").write_text(json.dumps(genes), encoding="utf-8")

    cell_cache = {}
    for cinfo in controls["cells"]:
        ci = cinfo["cell_idx"]
        ctrl_expr = np.array(cinfo["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        cell_cache[ci] = (
            cinfo["cell_id"],
            ctrl_expr,
            baseline,
            top_genes(ctrl_expr, genes, k=1000),
            top_genes(baseline, genes, k=1000),
        )

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    total_jobs = len(jobs)
    t_start = time.perf_counter()

    for idx, job in enumerate(jobs, 1):
        stem = job["filename_stem"]
        meta_path = raw_dir / f"{stem}.json"
        npz_path = raw_dir / f"{stem}.npz"
        if meta_path.exists() and npz_path.exists():
            print(f"[{idx:2d}/{total_jobs}] SKIP existing {stem}", flush=True)
            continue

        ci = job["cell_idx"]
        cell_id, ctrl_expr, baseline, src_str, mean_str = cell_cache[ci]
        pert_text = job["perturbation_text"]
        prompt = (
            f"{PREAMBLE}\n\n{pert_text}\n\n"
            f"Source: {src_str}\n\n"
            f"Mean Global prediction: {mean_str}\n"
            "Target: "
        )
        inputs = tokenizer(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to(model.device)

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id],
        )
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(**gen_kwargs)
        elapsed = time.perf_counter() - t0

        new_ids = outputs[0, inputs["input_ids"].shape[1]:]
        raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        up, down, res_vec, _, pred_lfc = reconstruct(
            raw_text, gene_to_idx, ctrl_expr, baseline, decoder
        )
        mean_shift_lfc = baseline - ctrl_expr

        np.savez_compressed(
            npz_path,
            residual_vec=res_vec,
            predicted_lfc=pred_lfc,
            mean_shift_lfc=mean_shift_lfc,
        )
        meta = {
            "cell_line_tag": job["cell_line_tag"],
            "condition_id": job["condition_id"],
            "cell_idx": ci,
            "cell_id": cell_id,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "generated_tokens": int(len(new_ids)),
            "elapsed_s": round(elapsed, 2),
            "n_up": len(up),
            "n_down": len(down),
            "perturbation_text": pert_text,
            "raw_text": raw_text,
            "up_genes": up,
            "down_genes": down,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        tot_m = (time.perf_counter() - t_start) / 60.0
        print(
            f"[{idx:2d}/{total_jobs}] {stem} | +{len(up)}/-{len(down)} genes "
            f"({len(new_ids)} tok, {elapsed:.1f}s, total {tot_m:.1f}m)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-controls", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--geo-dir", type=Path, default=Path("data/geo"))
    ap.add_argument("--genes-json", type=Path, default=Path("out/pilot/tahoe_genes.json"))
    ap.add_argument("--controls", type=Path, default=Path("out/mcf7/mcf7_controls.json"))
    ap.add_argument("--out", type=Path, default=Path("out/mcf7"))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()

    if args.prep_controls:
        prep_controls(args.geo_dir, args.genes_json, args.out)
        if not args.dry_run:
            return

    controls = json.loads(args.controls.read_text(encoding="utf-8"))
    jobs = build_jobs(controls)
    write_manifest(jobs, args.out)
    print(f"Dry-run validated {len(jobs)} jobs cleanly (temperature={args.temperature}, max_new_tokens={args.max_new_tokens}).")
    if args.dry_run:
        return

    run_gpu(jobs, controls, args.out, args.temperature, args.max_new_tokens)


if __name__ == "__main__":
    main()
