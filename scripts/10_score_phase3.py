"""Score Phase 3 + Exploratory Phase 3B outputs (PREREGISTRATION.md Amendment 4).

Reads out/phase3/raw/*.{json,npz} and reuses 5.0 uM Unknown single-drug runs
from out/pilot/raw/ for Stage 5 (dose sweep), Stage 6 (nutraceuticals vs decoys),
and Phase 3B (exploratory combinatorial synergy).

Writes summary CSVs under <phase3_dir>/:
  - stage3_stability.csv
  - stage5_dose.csv
  - stage6_decoys.csv
  - phase3b_synergy.csv

Usage:
  python -I scripts/10_score_phase3.py out/phase3 out/pilot
"""
from __future__ import annotations

import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

NRF2_GENES = [
    "NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SLC7A11",
    "SRXN1", "AKR1C1", "AKR1B10", "G6PD", "FTL", "FTH1",
]


def rbo(list1: list[str], list2: list[str], p: float = 0.98, depth: int = 200) -> float:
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


def jaccard(list1: list[str], list2: list[str], depth: int = 200) -> float:
    s1, s2 = set(list1[:depth]), set(list2[:depth])
    if not s1 and not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def signed_tokens(meta: dict) -> list[str]:
    out, seen = [], set()
    for tok in meta.get("raw_text", "").split():
        if len(tok) >= 2 and tok[0] in ("+", "-"):
            t = tok[0] + tok[1:].upper()
            if t not in seen:
                seen.add(t)
                out.append(t)
    return out


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s).strip("_")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def mann_whitney_one_sided_greater(x: list[float], y: list[float]) -> tuple[float, float]:
    """One-sided Mann-Whitney U test (H1: x > y) using exact rank-sum normal approx."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan"), float("nan")
    combined = [(v, 0) for v in x] + [(v, 1) for v in y]
    combined.sort(key=lambda t: t[0])
    ranks = np.zeros(len(combined), dtype=np.float64)
    i = 0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[k] = avg_r
        i = j
    rx = sum(ranks[k] for k, (_, grp) in enumerate(combined) if grp == 0)
    u = rx - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    # Tie correction
    vals = [t[0] for t in combined]
    _, counts = np.unique(vals, return_counts=True)
    n_tot = nx + ny
    tie_corr = float(np.sum(counts ** 3 - counts)) / (n_tot * (n_tot - 1)) if n_tot > 1 else 0.0
    var = (nx * ny / 12.0) * (n_tot + 1.0 - tie_corr)
    if var <= 0:
        return float(u), 1.0
    z = (u - mu) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2.0))
    return float(u), float(p)


def load_stem(raw_dir: Path, stem: str) -> dict | None:
    mp = raw_dir / f"{stem}.json"
    np_p = raw_dir / f"{stem}.npz"
    if not (mp.exists() and np_p.exists()):
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    arr = np.load(np_p)
    return {
        "meta": meta,
        "res": arr["residual_vec"],
        "lfc": arr["predicted_lfc"],
        "toks": signed_tokens(meta),
        "ups": [g.upper() for g in meta.get("up_genes", [])],
        "dns": [g.upper() for g in meta.get("down_genes", [])],
    }


def load_cells(raw_dir: Path, cid: str, cell_indices: list[int]) -> dict | None:
    items = []
    for ci in cell_indices:
        it = load_stem(raw_dir, f"{cid}__cell{ci:02d}")
        if it is None:
            return None
        items.append(it)
    res_mean = np.mean([it["res"] for it in items], axis=0)
    lfc_mean = np.mean([it["lfc"] for it in items], axis=0)
    return {
        "items": items,
        "res": res_mean,
        "lfc": lfc_mean,
        "norm": float(np.linalg.norm(res_mean)),
        "mean_genes": float(np.mean([len(it["ups"]) + len(it["dns"]) for it in items])),
    }


def score_stage3(p3_dir: Path) -> None:
    raw_dir = p3_dir / "raw"
    rows = []
    print("=== 1. Stage 3: Stochastic Rank Stability (20 draws, temp=0.7, cell_idx=0, Unknown) ===")
    for drug in ("Resveratrol", "Quercetin", "Sulforaphane"):
        cid = f"Unknown__SMI_{slug(drug)}_rdkit__5uM"
        draws = []
        for d in range(20):
            it = load_stem(raw_dir, f"{cid}__cell00__draw{d:02d}")
            if it is not None:
                draws.append(it)
        if len(draws) < 2:
            print(f"  {drug:14s}: missing draws ({len(draws)} found)")
            continue
        rbos, jacs, rs = [], [], []
        for a, b in combinations(draws, 2):
            rbos.append(rbo(a["toks"], b["toks"], p=0.98, depth=200))
            jacs.append(jaccard(a["toks"], b["toks"], depth=200))
            rs.append(pearson(a["res"], b["res"]))
        m_rbo, m_jac, m_r = float(np.mean(rbos)), float(np.mean(jacs)), float(np.mean(rs))
        mean_genes = float(np.mean([len(d["ups"]) + len(d["dns"]) for d in draws]))
        verdict = "PASS" if (m_rbo >= 0.30 and m_r >= 0.40) else "FAIL"
        print(
            f"  {drug:14s} (n={len(draws):2d}, mean_genes={mean_genes:5.1f}): "
            f"RBO={m_rbo:.3f} (bar>=0.30) | Jaccard@200={m_jac:.3f} | res_r={m_r:.3f} (bar>=0.40) -> {verdict}"
        )
        rows.append([drug, len(draws), f"{mean_genes:.1f}", f"{m_rbo:.4f}", f"{m_jac:.4f}", f"{m_r:.4f}", verdict])

    if rows:
        with open(p3_dir / "stage3_stability.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["compound", "n_draws", "mean_genes", "mean_rbo_200", "mean_jaccard_200", "mean_residual_r", "verdict"])
            w.writerows(rows)


def score_stage5(p3_dir: Path, pilot_dir: Path) -> None:
    p3_raw, pil_raw = p3_dir / "raw", pilot_dir / "raw"
    rows = []
    print("\n=== 2. Stage 5: Dose Sensitivity (0.01, 0.05, 0.5, 5.0 uM, K=4 cells, Unknown) ===")
    for drug in ("Retinoic acid", "Resveratrol", "Quercetin", "Sulforaphane", "Trametinib"):
        by_conc = {}
        for conc in (0.01, 0.05, 0.5, 5.0):
            cid = f"Unknown__SMI_{slug(drug)}_rdkit__{conc:g}uM"
            src = pil_raw if conc == 5.0 else p3_raw
            c = load_cells(src, cid, [0, 1, 2, 3])
            if c is not None:
                by_conc[conc] = c
        if len(by_conc) < 2:
            print(f"  {drug:14s}: insufficient dose files")
            continue
        norms = {}
        top100 = {}
        for conc, c in sorted(by_conc.items()):
            abs_res = np.sort(np.abs(c["res"]))[::-1][:100]
            norms[conc] = c["norm"]
            top100[conc] = float(np.mean(abs_res))
        r_005_5 = pearson(by_conc[0.05]["res"], by_conc[5.0]["res"]) if (0.05 in by_conc and 5.0 in by_conc) else float("nan")
        r_001_5 = pearson(by_conc[0.01]["res"], by_conc[5.0]["res"]) if (0.01 in by_conc and 5.0 in by_conc) else float("nan")
        mono = (norms.get(5.0, 0) > norms.get(0.05, 0)) and (top100.get(5.0, 0) > top100.get(0.05, 0))
        norm_str = " -> ".join(f"{c:g}uM:{norms[c]:.3f}" for c in sorted(by_conc))
        top_str = " -> ".join(f"{c:g}uM:{top100[c]:.4f}" for c in sorted(by_conc))
        print(f"  {drug:14s} | L2 norms: {norm_str}")
        print(f"                 | top100 |res|: {top_str} | r(0.05,5)={r_005_5:+.3f}, r(0.01,5)={r_001_5:+.3f} | mono(5>0.05)={mono}")
        for conc in sorted(by_conc):
            rows.append([
                drug, conc, f"{norms[conc]:.4f}", f"{top100[conc]:.4f}",
                f"{by_conc[conc]['mean_genes']:.1f}", f"{r_005_5:.4f}", f"{r_001_5:.4f}", mono,
            ])

    if rows:
        with open(p3_dir / "stage5_dose.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["compound", "conc_uM", "residual_l2_norm", "top100_mean_abs_res", "mean_genes", "r_005_vs_5", "r_001_vs_5", "monotonic_5_gt_005"])
            w.writerows(rows)


def score_stage6(p3_dir: Path, pilot_dir: Path, g2i: dict[str, int]) -> None:
    p3_raw, pil_raw = p3_dir / "raw", pilot_dir / "raw"
    manifest_p = p3_dir / "phase3_manifest.csv"
    if not manifest_p.exists():
        return
    decoy_cids = []
    with open(manifest_p, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["module"] == "stage6" and (r["smiles_compound"], r["condition_id"]) not in decoy_cids:
                decoy_cids.append((r["smiles_compound"], r["condition_id"]))

    nutras = [
        ("Quercetin", f"Unknown__SMI_{slug('Quercetin')}_rdkit__5uM"),
        ("EGCG", f"Unknown__SMI_{slug('EGCG')}_rdkit__5uM"),
        ("Sulforaphane", f"Unknown__SMI_{slug('Sulforaphane')}_rdkit__5uM"),
    ]

    nrf2_idx = [g2i[g] for g in NRF2_GENES]
    nrf2_set = set(NRF2_GENES)
    rows = []
    nutra_nrf2_means, decoy_nrf2_means = [], []
    nutra_hits, decoy_hits = [], []

    print("\n=== 3. Stage 6: Decoy Null (3 absent nutraceuticals vs 20 absent decoys, Unknown, K=3) ===")
    sfn_ref = load_cells(pil_raw, f"Unknown__SMI_{slug('Sulforaphane')}_rdkit__5uM", [0, 1, 2])
    q_ref = load_cells(pil_raw, f"Unknown__SMI_{slug('Quercetin')}_rdkit__5uM", [0, 1, 2])

    for group, entries, src in [("nutraceutical", nutras, pil_raw), ("decoy", decoy_cids, p3_raw)]:
        for name, cid in entries:
            c = load_cells(src, cid, [0, 1, 2])
            if c is None:
                continue
            mean_nrf2 = float(np.mean(c["res"][nrf2_idx]))
            hits = float(np.mean([len(set(it["ups"][:200]) & nrf2_set) for it in c["items"]]))
            r_sfn = pearson(c["res"], sfn_ref["res"]) if sfn_ref else float("nan")
            r_q = pearson(c["res"], q_ref["res"]) if q_ref else float("nan")
            if group == "nutraceutical":
                nutra_nrf2_means.append(mean_nrf2)
                nutra_hits.append(hits)
            else:
                decoy_nrf2_means.append(mean_nrf2)
                decoy_hits.append(hits)
            rows.append([group, name, f"{c['norm']:.4f}", f"{mean_nrf2:+.4f}", f"{hits:.2f}", f"{r_sfn:+.4f}", f"{r_q:+.4f}"])
            if group == "nutraceutical":
                print(f"  [NUTRA] {name:16s}: norm={c['norm']:.3f} | NRF2_res={mean_nrf2:+.4f} | top200_up={hits:.2f}/12 | r_vs_SFN={r_sfn:+.3f} | r_vs_Quer={r_q:+.3f}")

    if decoy_nrf2_means:
        print(
            f"  [DECOY SUMMARY n={len(decoy_nrf2_means):2d}]: "
            f"NRF2_res mean={np.mean(decoy_nrf2_means):+.4f} (range {min(decoy_nrf2_means):+.4f}..{max(decoy_nrf2_means):+.4f}) | "
            f"top200_up mean={np.mean(decoy_hits):.2f}/12"
        )
        u_res, p_res = mann_whitney_one_sided_greater(nutra_nrf2_means, decoy_nrf2_means)
        u_hit, p_hit = mann_whitney_one_sided_greater(nutra_hits, decoy_hits)
        print(f"  Mann-Whitney (Nutra > Decoys): mean_NRF2_res U={u_res:.1f}, p={p_res:.4f} | top200_hits U={u_hit:.1f}, p={p_hit:.4f}")
        decoy_r_q = [float(r[6]) for r in rows if r[0] == "decoy"]
        decoy_r_sfn = [float(r[5]) for r in rows if r[0] == "decoy"]
        print(f"  Decoy distinctiveness: mean r_vs_Quercetin={np.mean(decoy_r_q):+.3f} (max {max(decoy_r_q):+.3f}), mean r_vs_SFN={np.mean(decoy_r_sfn):+.3f} (max {max(decoy_r_sfn):+.3f})")

    if rows:
        with open(p3_dir / "stage6_decoys.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["group", "compound", "residual_l2_norm", "mean_nrf2_residual", "mean_nrf2_top200_up", "r_vs_sulforaphane", "r_vs_quercetin"])
            w.writerows(rows)


def score_synergy(p3_dir: Path, pilot_dir: Path, genes: list[str]) -> None:
    p3_raw, pil_raw = p3_dir / "raw", pilot_dir / "raw"
    pairs = [
        ("Panobinostat", "Trametinib"),
        ("Quercetin", "Sulforaphane"),
        ("Quercetin", "EGCG"),
        ("Resveratrol", "Quercetin"),
    ]
    rows = []
    print("\n=== 4. Phase 3B (Exploratory): Combinatorial Synergy & Prompt-Order Audit (Unknown, 5+5 uM, K=3) ===")
    for a, b in pairs:
        ca = load_cells(pil_raw, f"Unknown__SMI_{slug(a)}_rdkit__5uM", [0, 1, 2])
        cb = load_cells(pil_raw, f"Unknown__SMI_{slug(b)}_rdkit__5uM", [0, 1, 2])
        cab = load_cells(p3_raw, f"SYNERGY__Unknown__{slug(a)}_plus_{slug(b)}__5uM", [0, 1, 2])
        cba = load_cells(p3_raw, f"SYNERGY__Unknown__{slug(b)}_plus_{slug(a)}__5uM", [0, 1, 2])
        if not (ca and cb and cab and cba):
            print(f"  {a} + {b}: missing files")
            continue

        r_order = pearson(cab["res"], cba["res"])
        rbo_order = float(np.mean([rbo(cab["items"][i]["toks"], cba["items"][i]["toks"]) for i in range(3)]))
        res_comb = 0.5 * (cab["res"] + cba["res"])
        res_add = ca["res"] + cb["res"]
        res_avg = 0.5 * (ca["res"] + cb["res"])

        r_vs_a = pearson(res_comb, ca["res"])
        r_vs_b = pearson(res_comb, cb["res"])
        r_vs_add = pearson(res_comb, res_add)
        r_vs_avg = pearson(res_comb, res_avg)
        delta_syn = res_comb - res_add
        syn_norm = float(np.linalg.norm(delta_syn))
        comb_norm = float(np.linalg.norm(res_comb))
        nonadd_frac = 1.0 - (r_vs_add ** 2 if not math.isnan(r_vs_add) else 0.0)

        top_pos = np.argsort(-delta_syn)[:5]
        top_neg = np.argsort(delta_syn)[:5]
        pos_str = ", ".join(f"{genes[i]}({delta_syn[i]:+.2f})" for i in top_pos)
        neg_str = ", ".join(f"{genes[i]}({delta_syn[i]:+.2f})" for i in top_neg)

        print(
            f"  {a} + {b}:\n"
            f"    Order invariance (A+B vs B+A): r={r_order:+.3f}, RBO={rbo_order:.3f} | "
            f"norms: A={ca['norm']:.3f}, B={cb['norm']:.3f}, A+B={comb_norm:.3f}, add={np.linalg.norm(res_add):.3f}\n"
            f"    Similarity: vs A r={r_vs_a:+.3f} | vs B r={r_vs_b:+.3f} | vs (A+B) add r={r_vs_add:+.3f} | non-add R^2 unexplained={nonadd_frac:.3f}\n"
            f"    Top non-additive (+): {pos_str}\n"
            f"    Top non-additive (-): {neg_str}"
        )
        rows.append([
            f"{a} + {b}", f"{r_order:.4f}", f"{rbo_order:.4f}",
            f"{ca['norm']:.4f}", f"{cb['norm']:.4f}", f"{comb_norm:.4f}", f"{np.linalg.norm(res_add):.4f}",
            f"{r_vs_a:.4f}", f"{r_vs_b:.4f}", f"{r_vs_add:.4f}", f"{r_vs_avg:.4f}",
            f"{syn_norm:.4f}", f"{nonadd_frac:.4f}",
        ])

    if rows:
        with open(p3_dir / "phase3b_synergy.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "pair", "order_r", "order_rbo", "norm_a", "norm_b", "norm_combo", "norm_add",
                "r_vs_a", "r_vs_b", "r_vs_add", "r_vs_avg", "nonadd_delta_norm", "unexplained_var_1_minus_r2",
            ])
            w.writerows(rows)


def main() -> None:
    p3_dir = Path(sys.argv[1])
    pilot_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out/pilot")

    genes_path = p3_dir / "tahoe_genes.json"
    if not genes_path.exists():
        genes_path = pilot_dir / "tahoe_genes.json"
    if not genes_path.exists():
        raise SystemExit("Missing tahoe_genes.json; run GPU sweep first.")
    genes = json.loads(genes_path.read_text(encoding="utf-8"))
    g2i = {g: i for i, g in enumerate(genes)}

    score_stage3(p3_dir)
    score_stage5(p3_dir, pilot_dir)
    score_stage6(p3_dir, pilot_dir, g2i)
    score_synergy(p3_dir, pilot_dir, genes)


if __name__ == "__main__":
    main()
