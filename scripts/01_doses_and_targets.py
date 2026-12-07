"""Stage 0b: real doses used in Tahoe-100M, and the training-set entries for our
target compounds. Reads only downloaded JSON; writes CSVs to out/.

Usage: python scripts/01_doses_and_targets.py <raw_dir> <out_dir>
"""
import ast
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

raw, out = sys.argv[1], sys.argv[2]


def load_rows(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(raw, pattern))):
        with open(f, encoding="utf-8") as fh:
            for r in json.load(fh)["rows"]:
                rows.append(r["row"])
    return rows


# ---------- doses ----------
samples = load_rows("samplemeta_*.json")
print("sample_metadata rows:", len(samples))

conc_all = Counter()
per_drug = defaultdict(set)
for r in samples:
    raw_dc = r.get("drugname_drugconc")
    if not raw_dc:
        continue
    try:
        parsed = ast.literal_eval(raw_dc)
    except Exception:
        continue
    for entry in parsed:
        if len(entry) >= 3:
            name, conc, unit = entry[0], entry[1], entry[2]
            conc_all[(conc, unit)] += 1
            per_drug[str(name).strip()].add((conc, unit))

print("\n--- every concentration used in Tahoe-100M ---")
for (conc, unit), n in sorted(conc_all.items()):
    print(f"  {conc} {unit}  ({n} samples)")

# ---------- our compounds in the training set ----------
drugs = load_rows("drugmeta_*.json")
print("\ndrug_metadata rows:", len(drugs))

WANT = {
    "resveratrol": "SEEN control",
    "retinoic acid": "SEEN control",
    "quercetin": "UNSEEN test",
    "sulforaphane": "UNSEEN test",
    "epigallocatechin": "UNSEEN test",
    "gallate": "UNSEEN test",
}
print("\n--- our five compounds, status in Tahoe drug_metadata ---")
found = {}
for r in drugs:
    n = str(r.get("drug") or "")
    low = n.lower()
    for w in WANT:
        if w in low:
            found[n] = r
for n, r in sorted(found.items()):
    print(f"  PRESENT: {n}")
    print(f"           smiles: {r.get('canonical_smiles')}")
    print(f"           cid: {r.get('pubchem_cid')}  targets: {r.get('targets')}  moa: {r.get('moa-fine')}")
    print(f"           doses: {sorted(per_drug.get(n.strip(), [])) or 'no sample rows matched this name'}")
for w, role in WANT.items():
    if not any(w in k.lower() for k in found):
        print(f"  ABSENT : {w}  ({role})")

# ---------- write the full compound table for Stage 1 ----------
os.makedirs(out, exist_ok=True)
path = os.path.join(out, "tahoe_compounds.csv")
with open(path, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["drug", "canonical_smiles", "pubchem_cid", "targets", "moa_fine",
                "human_approved", "doses_uM"])
    for r in drugs:
        name = str(r.get("drug") or "").strip()
        doses = sorted(c for c, u in per_drug.get(name, []) if u == "uM")
        w.writerow([r.get("drug"), r.get("canonical_smiles"), r.get("pubchem_cid"),
                    r.get("targets"), r.get("moa-fine"), r.get("human-approved"),
                    ";".join(str(d) for d in doses)])
print(f"\nwrote {path} ({len(drugs)} compounds)")

# how many have usable SMILES
n_smi = sum(1 for r in drugs if r.get("canonical_smiles"))
print(f"compounds with canonical_smiles: {n_smi} / {len(drugs)}")
