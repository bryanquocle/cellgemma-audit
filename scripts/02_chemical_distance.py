"""Stage 1: how far are our test compounds from CellGemma's training chemistry?

Morgan fingerprint Tanimoto similarity of each test compound against every
Tahoe-100M compound, benchmarked against the within-Tahoe nearest-neighbour
distribution. Also compares Murcko scaffolds.

Usage: python scripts/02_chemical_distance.py <out_dir>
Reads  out/tahoe_compounds.csv  (written by 01_doses_and_targets.py)
Writes out/chemical_distance.csv, out/tahoe_nn_baseline.csv
"""
import csv
import os
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
out = sys.argv[1]

# Test set. SMILES are PubChem ConnectivitySMILES (no stereo), which is the
# convention Tahoe-100M uses -- verified: Tahoe's resveratrol and retinoic acid
# strings are character-identical to PubChem ConnectivitySMILES.
TESTS = [
    ("Resveratrol", 445154, "C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O", "SEEN positive control"),
    ("Retinoic acid", 444795, "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C", "SEEN positive control"),
    ("Quercetin", 5280343, "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O", "UNSEEN test"),
    ("Sulforaphane", 5350, "CS(=O)CCCCN=C=S", "UNSEEN test"),
    ("EGCG", 65064,
     "C1C(C(OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O",
     "UNSEEN test"),
]

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
normalizer = rdMolStandardize.Normalizer()


def prep(smiles):
    """Parse, normalise, return (mol, fingerprint, murcko scaffold smiles)."""
    if not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        m = normalizer.normalize(m)
        m = rdMolStandardize.FragmentParent(m)
    except Exception:
        pass
    if m is None or m.GetNumAtoms() == 0:
        return None
    # standardisation can leave ring info stale; re-sanitise before fingerprinting
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    try:
        scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        scaf = ""
    return m, gen.GetFingerprint(m), scaf


# ---------- load the training chemistry ----------
train = []
with open(os.path.join(out, "tahoe_compounds.csv"), encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        p = prep(row["canonical_smiles"])
        if p:
            train.append({"name": row["drug"].strip(), "fp": p[1], "scaffold": p[2],
                          "moa": row["moa_fine"], "targets": row["targets"]})
print(f"training compounds parsed: {len(train)}")

# ---------- within-Tahoe nearest-neighbour baseline ----------
# For each training compound, its similarity to its closest OTHER training
# compound. This is the yardstick: a test compound is "in distribution" only if
# its best match is as good as a typical training compound's best match.
baseline = []
for i, a in enumerate(train):
    sims = DataStructs.BulkTanimotoSimilarity(a["fp"], [b["fp"] for j, b in enumerate(train) if j != i])
    baseline.append((a["name"], max(sims)))
vals = sorted(v for _, v in baseline)
n = len(vals)


def pct(p):
    return vals[min(n - 1, int(p / 100 * n))]


print("\n--- within-Tahoe nearest-neighbour Tanimoto (the yardstick) ---")
print(f"  median {pct(50):.3f}   10th pct {pct(10):.3f}   25th pct {pct(25):.3f}   "
      f"75th pct {pct(75):.3f}   min {vals[0]:.3f}")

with open(os.path.join(out, "tahoe_nn_baseline.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["drug", "nearest_neighbour_tanimoto"])
    for name, v in sorted(baseline, key=lambda x: -x[1]):
        w.writerow([name, f"{v:.4f}"])

# ---------- each test compound vs the training set ----------
rows = []
print("\n--- test compounds vs the 377 training compounds ---")
for name, cid, smi, role in TESTS:
    p = prep(smi)
    if not p:
        print(f"  {name}: FAILED to parse")
        continue
    _, fp, scaf = p
    sims = DataStructs.BulkTanimotoSimilarity(fp, [b["fp"] for b in train])
    ranked = sorted(zip(sims, train), key=lambda x: -x[0])
    best = ranked[0][0]
    # where does this sit in the baseline distribution?
    below = sum(1 for v in vals if v < best)
    percentile = 100.0 * below / n
    scaf_match = [b["name"] for b in train if b["scaffold"] and b["scaffold"] == scaf]
    print(f"\n  {name}  (CID {cid}, {role})")
    print(f"    max Tanimoto to training set : {best:.3f}  "
          f"(percentile {percentile:.0f} of the within-Tahoe yardstick)")
    print(f"    shares Murcko scaffold with  : {', '.join(scaf_match) if scaf_match else 'nothing in Tahoe'}")
    print("    5 nearest training compounds:")
    for s, b in ranked[:5]:
        print(f"      {s:.3f}  {b['name']}   [moa: {b['moa']}, targets: {b['targets']}]")
    rows.append({
        "compound": name, "cid": cid, "role": role,
        "max_tanimoto": round(best, 4),
        "percentile_vs_tahoe_nn": round(percentile, 1),
        "nearest": ranked[0][1]["name"],
        "scaffold_matches": ";".join(scaf_match),
        "top5": ";".join(f"{b['name']}:{s:.3f}" for s, b in ranked[:5]),
    })

with open(os.path.join(out, "chemical_distance.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nwrote {os.path.join(out, 'chemical_distance.csv')}")
