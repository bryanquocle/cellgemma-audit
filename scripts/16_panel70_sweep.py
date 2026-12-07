"""70-Compound Nutraceutical Substructure Generalization Sweep (PREREGISTRATION.md Amendment 7).

Reads out/exploratory_nutraceutical_panel.csv (70 RDKit-validated dietary bioactives
spanning flavonoids, gut metabolites, stilbenoids, curcuminoids, Allium organosulfurs,
cruciferous ITCs/indoles, alkaloids, triterpenoids, and carotenoids — from extreme OOD
max_tanimoto=0.066 to drug-adjacent >=0.45 and in-Tahoe 1.0).

By default skips the 6 compounds already generated identically (Unknown, RDKit canonical
SMILES, 5 uM, temperature=0.7) in out/pilot/raw/ (Quercetin, EGCG, Resveratrol,
Retinoic acid, Sulforaphane, Iberin), yielding 64 new compounds x 2 A549 cells = 128 jobs.

Usage:
  Dry-run locally (validates all SMILES, asserts unique slugs, writes manifest):
    python -I scripts/16_panel70_sweep.py --dry-run --panel out/exploratory_nutraceutical_panel.csv --out out/panel70

  Run on rented GPU:
    python scripts/16_panel70_sweep.py --panel exploratory_nutraceutical_panel.csv --out out/panel70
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

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

MODEL_ID = "google/cellgemma-e4b"

PILOT_ALREADY_RUN = {
    "Quercetin",
    "EGCG",
    "Resveratrol",
    "Retinoic acid",
    "Sulforaphane",
    "Iberin",
}

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def rdkit_canonical(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smi}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def build_jobs(panel_path: Path, k_cells: int, include_pilot: bool) -> list[dict]:
    with open(panel_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 70:
        raise ValueError(f"Expected 70 rows in {panel_path}, found {len(rows)}")

    # Assert unique slugs across all 70 compounds before filtering
    slug_map: dict[str, str] = {}
    for r in rows:
        name = r["compound"].strip()
        s = slug(name)
        if s in slug_map:
            raise ValueError(f"Slug collision: {name!r} and {slug_map[s]!r} both map to {s!r}")
        slug_map[s] = name

    jobs: list[dict] = []
    for r in rows:
        name = r["compound"].strip()
        if not include_pilot and name in PILOT_ALREADY_RUN:
            continue
        smi = rdkit_canonical(r["rdkit_canonical_smiles"].strip())
        cid = f"Unknown__SMI_{slug(name)}_rdkit__5uM"
        pert = f"Drug name: Unknown\nDrug SMILES: {smi}\nConcentration: 5 uM"
        for ci in range(k_cells):
            jobs.append({
                "compound": name,
                "compound_class": r["class"].strip(),
                "tahoe_status": r["tahoe_status"].strip(),
                "max_tanimoto": r["max_tanimoto"].strip(),
                "condition_id": cid,
                "prompt_drug_name": "Unknown",
                "smiles": smi,
                "concentration_um": "5",
                "cell_idx": ci,
                "filename_stem": f"{cid}__cell{ci:02d}",
                "perturbation_text": pert,
            })
    return jobs


def write_manifest(jobs: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "panel70_manifest.csv"
    cols = [
        "compound", "compound_class", "tahoe_status", "max_tanimoto",
        "condition_id", "prompt_drug_name", "smiles", "concentration_um",
        "cell_idx", "filename_stem",
    ]
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for j in jobs:
            w.writerow({k: j[k] for k in cols})
    print(f"Wrote {len(jobs)} jobs to {mpath}")


def run_gpu(jobs: list[dict], out_dir: Path, temperature: float, max_new_tokens: int) -> None:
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

    controls_all = load_hf_json("controls_sample.json")["tahoe"]
    genes = [g.upper() for g in controls_all["genes"]]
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

    needed_cells = sorted({j["cell_idx"] for j in jobs})
    cell_cache = {}
    for ci in needed_cells:
        ctrl_expr = np.array(controls_all["cells"][ci]["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        cell_cache[ci] = (
            controls_all["cells"][ci]["cell_id"],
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
            print(f"[{idx:3d}/{total_jobs}] SKIP existing {stem}", flush=True)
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
            "compound": job["compound"],
            "compound_class": job["compound_class"],
            "tahoe_status": job["tahoe_status"],
            "max_tanimoto": job["max_tanimoto"],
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
            f"[{idx:3d}/{total_jobs}] {stem} | +{len(up)}/-{len(down)} genes "
            f"({len(new_ids)} tok, {elapsed:.1f}s, total {tot_m:.1f}m)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--panel", type=Path, default=Path("out/exploratory_nutraceutical_panel.csv"))
    ap.add_argument("--out", type=Path, default=Path("out/panel70"))
    ap.add_argument("--k-cells", type=int, default=2)
    ap.add_argument("--include-pilot", action="store_true", help="Also run the 6 compounds already in out/pilot/raw")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()

    jobs = build_jobs(args.panel, args.k_cells, args.include_pilot)
    write_manifest(jobs, args.out)
    print(f"Dry-run validated {len(jobs)} jobs ({len(jobs) // args.k_cells} compounds x {args.k_cells} cells, temp={args.temperature}).")
    if args.dry_run:
        return

    run_gpu(jobs, args.out, args.temperature, args.max_new_tokens)


if __name__ == "__main__":
    main()
