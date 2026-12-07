"""Phase 3 + Exploratory Phase 3B Sweep for CellGemma (PREREGISTRATION.md Amendment 4).

Uses the winning RDKit canonical aromatic SMILES format (confirmed in Phase 2:
mean residual_r = +0.303 vs +0.158 Kekule), temperature=0.7, max_new_tokens=2048.

Modules (204 total generations):
  - stage3  : Stochastic stability (20 draws on cell_idx=0 x 3 compounds, Unknown, 5 uM) = 60
  - stage5  : Dose sweep (0.01, 0.05, 0.5 uM x 5 compounds x 4 cells, Unknown; reuses 5 uM from pilot) = 60
  - stage6  : Decoy null (20 absent non-electrophilic decoys x 3 cells, Unknown, 5 uM) = 60
  - synergy : Exploratory Phase 3B (4 pairs x 2 prompt orders x 3 cells, Unknown, 5 uM) = 24

Usage:
  Dry-run locally (validates SMILES, asserts 0 Tahoe overlaps for all 20 decoys, writes manifest):
    python -I scripts/09_phase3_sweep.py --dry-run --out out/phase3 --tahoe-csv out/tahoe_compounds.csv

  Run on rented GPU:
    python 09_phase3_sweep.py --module all --out out/phase3
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Core study compounds (ConnectivitySMILES -> canonicalized with RDKit)
COMPOUNDS = {
    "Retinoic acid": "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C",
    "Resveratrol": "C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O",
    "Panobinostat": "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
    "Trametinib": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
    "Quercetin": "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O",
    "EGCG": "C1C(C(OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O",
    "Sulforaphane": "CS(=O)CCCCN=C=S",
}

# Pre-specified 20 absent, non-electrophilic, non-NRF2 small-molecule decoys (Stage 6)
DECOYS = {
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Theobromine": "CN1C=NC2=C1C(=O)NC(=O)N2C",
    "Vanillin": "COC1=C(C=CC(=C1)C=O)O",
    "Acetaminophen": "CC(=O)NC1=CC=C(C=C1)O",
    "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Ketoprofen": "CC(C1=CC(=CC=C1)C(=O)C2=CC=CC=C2)C(=O)O",
    "Niacinamide": "C1=CC(=CN=C1)C(=O)N",
    "Melatonin": "CC(=O)NCCC1=CNC2=C1C=C(C=C2)OC",
    "L-Tryptophan": "C1=CC=C2C(=C1)C(=CN2)CC(C(=O)O)N",
    "L-Phenylalanine": "C1=CC=C(C=C1)CC(C(=O)O)N",
    "Metformin": "CN(C)C(=N)NC(=N)N",
    "Atenolol": "CC(C)NCC(COC1=CC=C(C=C1)CC(=O)N)O",
    "Propranolol": "CC(C)NCC(COC1=CC=CC2=CC=CC=C21)O",
    "Loratadine": "CCOC(=O)N1CCC(=C2C3=C(CCC4=C2N=CC=C4)C=C(C=C3)Cl)CC1",
    "Cetirizine": "C1CN(CCN1CCOCC(=O)O)C(C2=CC=CC=C2)C3=CC=C(C=C3)Cl",
    "Famotidine": "C1=C(NC(=N1)N=C(N)N)CSCCC(=NS(=O)(=O)N)N",
    "Gabapentin": "C1CCC(CC1)(CC(=O)O)CN",
    "Losartan": "CCCCC1=NC(=C(N1CC2=CC=C(C=C2)C3=CC=CC=C3C4=NNN=N4)CO)Cl",
    "D-Mannitol": "C(C(C(C(C(CO)O)O)O)O)O",
    "Sucrose": "C(C1C(C(C(C(O1)OC2(C(C(C(O2)CO)O)O)CO)O)O)O)O",
}

ALL_SMILES = {**COMPOUNDS, **DECOYS}


def rdkit_canonical(smi: str, isomeric: bool = False) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smi}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def build_jobs(module: str) -> list[dict]:
    """Builds individual generation jobs across Stages 3, 5, 6 and Exploratory Phase 3B."""
    jobs: list[dict] = []

    # 1. Stage 3: Stochastic rank stability (20 draws on cell_idx=0 x 3 compounds, Unknown, 5 uM)
    if module in ("stage3", "all"):
        for drug in ("Resveratrol", "Quercetin", "Sulforaphane"):
            smi = rdkit_canonical(ALL_SMILES[drug])
            cid = f"Unknown__SMI_{slug(drug)}_rdkit__5uM"
            pert = f"Drug name: Unknown\nDrug SMILES: {smi}\nConcentration: 5 uM"
            for d in range(20):
                jobs.append({
                    "module": "stage3",
                    "condition_id": cid,
                    "prompt_drug_name": "Unknown",
                    "smiles_compound": drug,
                    "smiles": smi,
                    "concentration_um": "5",
                    "cell_idx": 0,
                    "draw_idx": d,
                    "filename_stem": f"{cid}__cell00__draw{d:02d}",
                    "perturbation_text": pert,
                })

    # 2. Stage 5: Dose sweep (0.01, 0.05, 0.5 uM x 5 compounds x 4 cells; 5.0 uM reused from out/pilot)
    if module in ("stage5", "all"):
        for drug in ("Retinoic acid", "Resveratrol", "Quercetin", "Sulforaphane", "Trametinib"):
            smi = rdkit_canonical(ALL_SMILES[drug])
            for conc in (0.01, 0.05, 0.5):
                cid = f"Unknown__SMI_{slug(drug)}_rdkit__{conc:g}uM"
                pert = f"Drug name: Unknown\nDrug SMILES: {smi}\nConcentration: {conc:g} uM"
                for ci in range(4):
                    jobs.append({
                        "module": "stage5",
                        "condition_id": cid,
                        "prompt_drug_name": "Unknown",
                        "smiles_compound": drug,
                        "smiles": smi,
                        "concentration_um": f"{conc:g}",
                        "cell_idx": ci,
                        "draw_idx": 0,
                        "filename_stem": f"{cid}__cell{ci:02d}",
                        "perturbation_text": pert,
                    })

    # 3. Stage 6: Decoy null (20 absent non-electrophilic decoys x 3 cells, Unknown, 5 uM)
    if module in ("stage6", "all"):
        for decoy in DECOYS:
            smi = rdkit_canonical(ALL_SMILES[decoy])
            cid = f"Unknown__SMI_{slug(decoy)}_rdkit__5uM"
            pert = f"Drug name: Unknown\nDrug SMILES: {smi}\nConcentration: 5 uM"
            for ci in range(3):
                jobs.append({
                    "module": "stage6",
                    "condition_id": cid,
                    "prompt_drug_name": "Unknown",
                    "smiles_compound": decoy,
                    "smiles": smi,
                    "concentration_um": "5",
                    "cell_idx": ci,
                    "draw_idx": 0,
                    "filename_stem": f"{cid}__cell{ci:02d}",
                    "perturbation_text": pert,
                })

    # 4. Exploratory Phase 3B: Combinatorial synergy (4 pairs x 2 prompt orders x 3 cells, Unknown, 5 uM)
    if module in ("synergy", "all"):
        pairs = [
            ("Panobinostat", "Trametinib"),
            ("Quercetin", "Sulforaphane"),
            ("Quercetin", "EGCG"),
            ("Resveratrol", "Quercetin"),
        ]
        for a, b in pairs:
            for first, second in ((a, b), (b, a)):
                smi1 = rdkit_canonical(ALL_SMILES[first])
                smi2 = rdkit_canonical(ALL_SMILES[second])
                cid = f"SYNERGY__Unknown__{slug(first)}_plus_{slug(second)}__5uM"
                pert = (
                    f"Drug name: Unknown\nDrug SMILES: {smi1}\nConcentration: 5 uM\n"
                    f"Drug name: Unknown\nDrug SMILES: {smi2}\nConcentration: 5 uM"
                )
                for ci in range(3):
                    jobs.append({
                        "module": "synergy",
                        "condition_id": cid,
                        "prompt_drug_name": "Unknown",
                        "smiles_compound": f"{first}+{second}",
                        "smiles": f"{smi1} + {smi2}",
                        "concentration_um": "5+5",
                        "cell_idx": ci,
                        "draw_idx": 0,
                        "filename_stem": f"{cid}__cell{ci:02d}",
                        "perturbation_text": pert,
                    })

    return jobs


def check_decoys_against_tahoe(tahoe_csv: Path) -> None:
    """Validates all 20 decoys with RDKit and verifies zero exact SMILES/name match in Tahoe-100M."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tahoe_names = set()
    tahoe_smis = {}
    tahoe_fps = []
    with open(tahoe_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("drug") or "").strip()
            tahoe_names.add(name.lower())
            smi_raw = (row.get("canonical_smiles") or "").strip()
            if not smi_raw:
                continue
            mol = Chem.MolFromSmiles(smi_raw)
            if mol is None:
                continue
            c_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            tahoe_smis[c_smi] = name
            tahoe_fps.append((name, gen.GetFingerprint(mol)))

    print(f"Checking {len(DECOYS)} decoys against {len(tahoe_fps)} Tahoe training compounds...")
    overlaps = []
    for decoy, smi in DECOYS.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid decoy SMILES: {decoy}"
        c_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        fp = gen.GetFingerprint(mol)
        sims = DataStructs.BulkTanimotoSimilarity(fp, [x[1] for x in tahoe_fps])
        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        best_name, best_sim = tahoe_fps[best_idx][0], sims[best_idx]
        name_hit = decoy.lower() in tahoe_names
        smi_hit = tahoe_smis.get(c_smi)
        if name_hit or smi_hit:
            overlaps.append((decoy, name_hit, smi_hit))
        print(
            f"  {decoy:16s} | rdkit={c_smi:56s} | "
            f"nearest_Tahoe={best_name} ({best_sim:.3f})"
        )
    if overlaps:
        raise SystemExit(f"OVERLAP DETECTED in decoys: {overlaps}")
    print("OK: 0/20 decoys overlap Tahoe-100M by name or canonical SMILES.\n")


def write_manifest(jobs: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "phase3_manifest.csv"
    fields = [
        "module", "condition_id", "prompt_drug_name", "smiles_compound",
        "smiles", "concentration_um", "cell_idx", "draw_idx", "filename_stem",
    ]
    with open(mpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for j in jobs:
            w.writerow({k: j[k] for k in fields})
    return mpath


def run_gpu_inference(jobs: list[dict], out_dir: Path, max_new_tokens: int, temperature: float) -> None:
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
        up, down, residual_vec, predicted_expr, predicted_lfc = reconstruct(
            raw_text, gene_to_idx, ctrl_expr, baseline, decoder
        )

        meta = {
            "module": job["module"],
            "condition_id": job["condition_id"],
            "cell_idx": ci,
            "draw_idx": job["draw_idx"],
            "cell_id": cell_id,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "generated_tokens": int(new_ids.shape[0]),
            "elapsed_s": round(elapsed, 2),
            "n_up": len(up),
            "n_down": len(down),
            "perturbation_text": pert_text,
            "raw_text": raw_text,
            "up_genes": up,
            "down_genes": down,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        np.savez_compressed(
            npz_path,
            residual_vec=residual_vec.astype(np.float32),
            predicted_lfc=predicted_lfc.astype(np.float32),
            mean_shift_lfc=(baseline - ctrl_expr).astype(np.float32),
        )
        tot_min = (time.perf_counter() - t_start) / 60.0
        print(
            f"[{idx:3d}/{total_jobs}] ({job['module']}) {stem} | "
            f"+{len(up)}/-{len(down)} genes ({new_ids.shape[0]} tok, {elapsed:.1f}s, total {tot_min:.1f}m)",
            flush=True,
        )

    print("ALL PHASE 3 GENERATIONS COMPLETE.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="CellGemma Amendment 4 Phase 3 + Exploratory Synergy Sweep")
    ap.add_argument("--module", choices=["stage3", "stage5", "stage6", "synergy", "all"], default="all")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="out/phase3")
    ap.add_argument("--tahoe-csv", default="out/tahoe_compounds.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    jobs = build_jobs(args.module)
    mpath = write_manifest(jobs, out_dir)

    by_mod = {}
    for j in jobs:
        by_mod[j["module"]] = by_mod.get(j["module"], 0) + 1
    print(f"Module={args.module} | temperature={args.temperature} | max_new_tokens={args.max_new_tokens}")
    print(f"Job counts by module: {by_mod} -> TOTAL = {len(jobs)}")
    print(f"Manifest written: {mpath}\n")

    if args.dry_run:
        # Validate all main compounds too
        for name, smi in COMPOUNDS.items():
            print(f"  compound {name:16s} -> rdkit={rdkit_canonical(smi)}")
        print()
        tahoe_p = Path(args.tahoe_csv)
        if tahoe_p.exists():
            check_decoys_against_tahoe(tahoe_p)
        else:
            print(f"WARNING: {tahoe_p} not found; skipping Tahoe overlap check.")
        syn_sample = next((j for j in jobs if j["module"] == "synergy"), None)
        if syn_sample:
            print("Sample synergy perturbation prompt:")
            for ln in syn_sample["perturbation_text"].splitlines():
                print(f"  {ln}")
        print("\nDRY RUN PASSED (zero GPU used).")
        return

    run_gpu_inference(jobs, out_dir, args.max_new_tokens, args.temperature)


if __name__ == "__main__":
    main()
