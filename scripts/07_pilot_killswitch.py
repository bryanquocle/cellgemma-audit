"""Phase 2 Kill-Switch Inference Pilot for CellGemma (PREREGISTRATION.md Amendment 3).

Runs directly via the google/cellgemma-e4b model card pipeline (max_new_tokens=8192,
no Space 1024-token truncation, no forced RDKit canonicalization when testing Kekule
SMILES, and full control over omitted-SMILES / Unknown-name ablations).

Two-step execution on a rented GPU (or dry-run locally with zero GPU):
  1. Dry-run locally (validates all SMILES, builds manifest, checks prompt counts):
       python -I scripts/07_pilot_killswitch.py --dry-run --out out/pilot

  2. Run SMILES-format check first (~80 generations, ~2 min on L4/A10G/4090):
       python scripts/07_pilot_killswitch.py --stage smiles_check --out out/pilot

  3. Run Stage 2 + Stage 4 kill-switch pilot using the winning SMILES format
     (default: rdkit; pass --smiles-format kekule if smiles_check prefers kekule):
       python scripts/07_pilot_killswitch.py --stage killswitch --smiles-format rdkit --out out/pilot

  Or run everything in one pass (runs smiles_check + killswitch):
       python scripts/07_pilot_killswitch.py --stage all --smiles-format rdkit --out out/pilot

Every individual (condition_id, cell_idx) completion is cached to disk immediately
under <out>/raw/ so interrupted runs resume cleanly and all raw LLM outputs are
preserved for Zenodo deposit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from rdkit import Chem

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Exact Tahoe ConnectivitySMILES (Kekule) from out/tahoe_compounds.csv & PubChem
COMPOUNDS = {
    # In-training Tahoe controls
    "Resveratrol": {
        "status": "in_training",
        "kekule": "C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O",
    },
    "Retinoic acid": {
        "status": "in_training",
        "kekule": "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C",
    },
    "Panobinostat": {
        "status": "in_training",
        "kekule": "CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO",
    },
    "Trametinib": {
        "status": "in_training",
        "kekule": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
    },
    "Bortezomib": {
        "status": "in_training",
        "kekule": "B(C(CC(C)C)NC(=O)C(CC1=CC=CC=C1)NC(=O)C2=NC=CN=C2)(O)O",
    },
    "Rutin (trihydrate)": {
        "status": "in_training",
        "kekule": "CC1C(C(C(C(O1)OCC2C(C(C(C(O2)OC3=C(OC4=CC(=CC(=C4C3=O)O)O)C5=CC(=C(C=C5)O)O)O)O)O)O)O)O.O.O.O",
    },
    "Gallic acid": {
        "status": "in_training",
        "kekule": "C1=C(C=C(C(=C1O)O)O)C(=O)O",
    },
    # Absent nutraceuticals
    "Quercetin": {
        "status": "absent",
        "kekule": "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O",
    },
    "EGCG": {
        "status": "absent",
        "kekule": "C1C(C(OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O",
    },
    "Sulforaphane": {
        "status": "absent",
        "kekule": "CS(=O)CCCCN=C=S",
    },
    # Chemistry vs textbook-SMILES recognition controls (Amendment 3)
    "Iberin": {
        "status": "absent_triad",
        "kekule": "CS(=O)CCCN=C=S",
    },
    "Methylsulfinylbutane": {
        "status": "absent_triad_inert",
        "kekule": "CS(=O)CCCC",
    },
}


def rdkit_canonical(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smi}")
    return Chem.MolToSmiles(mol, canonical=True)


def get_smiles(compound: str, fmt: str) -> str:
    kek = COMPOUNDS[compound]["kekule"]
    if fmt == "kekule":
        # Still validate with RDKit without altering text
        if Chem.MolFromSmiles(kek) is None:
            raise ValueError(f"Invalid Kekule SMILES for {compound}: {kek}")
        return kek
    if fmt == "rdkit":
        return rdkit_canonical(kek)
    raise ValueError(f"Unknown SMILES format: {fmt}")


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def build_conditions(stage: str, smiles_format: str) -> list[dict]:
    """Builds the deduplicated list of Amendment 3 pilot conditions."""
    conds: dict[str, dict] = {}

    def add(group: str, prompt_name: str, smiles_src: str | None, fmt: str, conc_um: float, role: str):
        smi_str = "" if smiles_src is None else get_smiles(smiles_src, fmt)
        smi_label = "NONE" if smiles_src is None else f"{slug(smiles_src)}_{fmt}"
        cid = f"{slug(prompt_name)}__SMI_{smi_label}__{conc_um:g}uM"
        if cid not in conds:
            conds[cid] = {
                "condition_id": cid,
                "groups": [group],
                "roles": [role],
                "prompt_drug_name": prompt_name,
                "smiles_compound": smiles_src or "NONE",
                "smiles_format": "NONE" if smiles_src is None else fmt,
                "smiles": smi_str,
                "concentration_um": conc_um,
            }
        else:
            if group not in conds[cid]["groups"]:
                conds[cid]["groups"].append(group)
            if role not in conds[cid]["roles"]:
                conds[cid]["roles"].append(role)

    # Part A: Unconfounded SMILES-format check (masked name, 4 aromatic in-training Tahoe drugs)
    if stage in ("smiles_check", "all"):
        for drug in ("Resveratrol", "Panobinostat", "Trametinib", "Bortezomib"):
            for fmt in ("kekule", "rdkit"):
                add("smiles_check", "Unknown", drug, fmt, 5.0, f"smiles_check_{fmt}")

    # Part B + C: Stage 2 round-trip + Stage 4 symmetric 2x2 swap + Unknown + name-only + Chemistry triad
    if stage in ("killswitch", "all"):
        # Stage 2 positive controls (in-training, matched name + SMILES)
        for drug in ("Retinoic acid", "Resveratrol", "Panobinostat", "Trametinib", "Bortezomib"):
            add("stage2_roundtrip", drug, drug, smiles_format, 5.0, "stage2_control")

        # Stage 4 symmetric 2x2 pairs (in-training + absent)
        pairs = [
            ("stage4_intraining", "Retinoic acid", "Panobinostat"),
            ("stage4_intraining", "Resveratrol", "Trametinib"),
            ("stage4_absent", "Quercetin", "Sulforaphane"),
            ("stage4_absent", "EGCG", "Retinoic acid"),
            ("stage4_aglycone_glycoside", "Quercetin", "Rutin (trihydrate)"),
        ]
        for grp, a, b in pairs:
            # Matched (A, A) and (B, B)
            add(grp, a, a, smiles_format, 5.0, "matched")
            add(grp, b, b, smiles_format, 5.0, "matched")
            # Swapped (B_name, A_smiles) and (A_name, B_smiles)
            add(grp, b, a, smiles_format, 5.0, f"swap_{slug(b)}_name__{slug(a)}_smi")
            add(grp, a, b, smiles_format, 5.0, f"swap_{slug(a)}_name__{slug(b)}_smi")
            # Masked name (Unknown, A_smiles) and (Unknown, B_smiles)
            add(grp, "Unknown", a, smiles_format, 5.0, "unknown_name")
            add(grp, "Unknown", b, smiles_format, 5.0, "unknown_name")
            # Omitted SMILES (name-only)
            add(grp, a, None, smiles_format, 5.0, "name_only")
            add(grp, b, None, smiles_format, 5.0, "name_only")

        # Chemistry vs textbook-SMILES recognition triad (all under Drug name: Unknown)
        for drug in ("Sulforaphane", "Iberin", "Methylsulfinylbutane"):
            add("stage4_chem_triad", "Unknown", drug, smiles_format, 5.0, "chem_triad_unknown")
        # Also run Gallic acid (EGCG 1-NN) under matched + Unknown
        add("stage4_1nn", "Gallic acid", "Gallic acid", smiles_format, 5.0, "matched_1nn")
        add("stage4_1nn", "Unknown", "Gallic acid", smiles_format, 5.0, "unknown_1nn")

    out = []
    for c in conds.values():
        c["groups"] = ";".join(c["groups"])
        c["roles"] = ";".join(c["roles"])
        out.append(c)
    return out


def format_perturbation_text(cond: dict) -> str:
    lines = [f"Drug name: {cond['prompt_drug_name']}"]
    if cond["smiles"]:
        lines.append(f"Drug SMILES: {cond['smiles']}")
    lines.append(f"Concentration: {cond['concentration_um']:g} uM")
    return "\n".join(lines)


def write_manifest(conds: list[dict], out_dir: Path, n_cells: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "pilot_manifest.csv"
    fields = [
        "condition_id", "groups", "roles", "prompt_drug_name",
        "smiles_compound", "smiles_format", "smiles", "concentration_um", "n_cells",
    ]
    with open(mpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in conds:
            row = dict(c)
            row["n_cells"] = n_cells
            w.writerow(row)
    return mpath


def run_gpu_inference(conds: list[dict], out_dir: Path, n_cells: int, max_new_tokens: int, temperature: float):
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

    def reconstruct(text: str, genes: list[str], gene_to_idx: dict[str, int],
                    ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: nn.Module):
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

    # Precompute A549 control prompts for cell_idx 0..n_cells-1
    cell_cache = []
    for ci in range(n_cells):
        ctrl_expr = np.array(controls_all["cells"][ci]["expression"], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec)
        src_str = top_genes(ctrl_expr, genes, k=1000)
        mean_str = top_genes(baseline, genes, k=1000)
        cell_cache.append((ci, controls_all["cells"][ci]["cell_id"], ctrl_expr, baseline, src_str, mean_str))

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    total_jobs = len(conds) * n_cells
    done = 0
    t_start = time.perf_counter()

    for cond in conds:
        cid = cond["condition_id"]
        pert_text = format_perturbation_text(cond)
        for ci, cell_id, ctrl_expr, baseline, src_str, mean_str in cell_cache:
            done += 1
            meta_path = raw_dir / f"{cid}__cell{ci:02d}.json"
            npz_path = raw_dir / f"{cid}__cell{ci:02d}.npz"
            if meta_path.exists() and npz_path.exists():
                continue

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
                raw_text, genes, gene_to_idx, ctrl_expr, baseline, decoder
            )

            meta = {
                "condition_id": cid,
                "cell_idx": ci,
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
                f"[{done:3d}/{total_jobs}] {cid} cell={ci:02d} | "
                f"+{len(up)}/-{len(down)} genes ({new_ids.shape[0]} tok, {elapsed:.1f}s, total {tot_min:.1f}m)",
                flush=True,
            )

    print("ALL PILOT GENERATIONS COMPLETE.", flush=True)


def main():
    ap = argparse.ArgumentParser(description="CellGemma Amendment 3 Kill-Switch Pilot")
    ap.add_argument("--stage", choices=["smiles_check", "killswitch", "all"], default="all")
    ap.add_argument("--smiles-format", choices=["rdkit", "kekule"], default="rdkit")
    ap.add_argument("--n-cells", type=int, default=10, help="Number of A549 control cells (Amendment 3: 10)")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="out/pilot")
    ap.add_argument("--dry-run", action="store_true", help="Validate SMILES & write manifest without GPU")
    args = ap.parse_args()

    out_dir = Path(args.out)
    conds = build_conditions(args.stage, args.smiles_format)
    mpath = write_manifest(conds, out_dir, args.n_cells)

    print(f"Stage={args.stage} | smiles_format={args.smiles_format} | n_cells={args.n_cells}")
    print(f"Unique conditions: {len(conds)}  ->  Total single-cell generations: {len(conds) * args.n_cells}")
    print(f"Manifest written: {mpath}\n")

    print("SMILES validation check (Kekule vs RDKit canonical):")
    for name, info in COMPOUNDS.items():
        kek = info["kekule"]
        rdk = rdkit_canonical(kek)
        diff = "DIFF" if kek != rdk else "same"
        print(f"  {name:22s} [{diff:4s}] rdkit={rdk}")

    if args.dry_run:
        print("\nSample formatted prompts (first 3 conditions):")
        for c in conds[:3]:
            print(f"  --- {c['condition_id']} ({c['groups']}) ---")
            for ln in format_perturbation_text(c).splitlines():
                print(f"    {ln}")
        print("\nDRY RUN PASSED (zero GPU used).")
        return

    run_gpu_inference(conds, out_dir, args.n_cells, args.max_new_tokens, args.temperature)


if __name__ == "__main__":
    main()
