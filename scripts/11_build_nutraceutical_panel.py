"""Build and RDKit-validate an exploratory 70-compound nutraceutical panel
(5 core study compounds + 65 additional dietary bioactives across 11 classes,
including a full 17-compound Allium cysteine sulfoxide / thiosulfinate / sulfide
series), and map each compound against Tahoe-100M training chemistry.

Kept strictly separate from the pre-registered 5-compound falsification audit.

Usage:
  python -I scripts/11_build_nutraceutical_panel.py out
Reads  out/tahoe_compounds.csv, out/tahoe_nn_baseline.csv
Writes out/exploratory_nutraceutical_panel.csv
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# (name, class, role_note, smiles)
PANEL = [
    # --- Flavonols (4) ---
    ("Quercetin", "Flavonols", "Core study aglycone (absent; nearest Rutin)", "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O"),
    ("Kaempferol", "Flavonols", "Dietary flavonol aglycone", "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"),
    ("Fisetin", "Flavonols", "Senolytic dietary flavonol", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)ccc12"),
    ("Myricetin", "Flavonols", "Tri-hydroxy B-ring flavonol", "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12"),
    # --- Flavones (4) ---
    ("Apigenin", "Flavones", "Parsley/chamomile flavone aglycone", "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"),
    ("Luteolin", "Flavones", "Dietary flavone aglycone", "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
    ("Baicalein", "Flavones", "Aglycone of Tahoe-seen Baicalin", "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12"),
    ("Chrysin", "Flavones", "Honey/propolis flavone", "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12"),
    # --- Flavanones (2) ---
    ("Naringenin", "Flavanones", "Citrus flavanone aglycone", "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21"),
    ("Hesperetin", "Flavanones", "Aglycone of Tahoe-seen Hesperidin", "COc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1O"),
    # --- Anthocyanidins (4) ---
    ("Cyanidin", "Anthocyanidins", "Berry anthocyanidin aglycone", "Oc1cc(O)c2cc(O)c(-c3ccc(O)c(O)c3)[o+]c2c1"),
    ("Delphinidin", "Anthocyanidins", "Tri-hydroxy B-ring anthocyanidin", "Oc1cc(O)c2cc(O)c(-c3cc(O)c(O)c(O)c3)[o+]c2c1"),
    ("Pelargonidin", "Anthocyanidins", "Strawberry anthocyanidin", "Oc1cc(O)c2cc(O)c(-c3ccc(O)cc3)[o+]c2c1"),
    ("Malvidin", "Anthocyanidins", "Grape/blueberry dimethoxy anthocyanidin", "COc1cc(-c2[o+]c3cc(O)cc(O)c3cc2O)cc(OC)c1O"),
    # --- Flavan-3-ols (2) ---
    ("EGCG", "Flavan-3-ols", "Core study green tea catechin gallate", "C1C(C(OC2=CC(=CC(=C21)O)O)C3=CC(=C(C(=C3)O)O)O)OC(=O)C4=CC(=C(C(=C4)O)O)O"),
    ("Epicatechin", "Flavan-3-ols", "Cocoa/tea monomeric flavanol", "Oc1cc(O)c2c(c1)OC(c1ccc(O)c(O)c1)C(O)C2"),
    # --- Isoflavones, Lignans & Gut Metabolites (9) ---
    ("Genistein", "Isoflavones & Gut Metabolites", "Soy isoflavone aglycone", "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12"),
    ("Daidzein", "Isoflavones & Gut Metabolites", "Aglycone of Tahoe-seen Daidzin", "O=c1c(-c2ccc(O)cc2)coc2cc(O)ccc12"),
    ("Equol", "Isoflavones & Gut Metabolites", "Gut microbial metabolite of daidzein", "Oc1ccc(C2CCc3ccc(O)cc3OC2)cc1"),
    ("Ellagic acid", "Isoflavones & Gut Metabolites", "Ellagitannin aglycone precursor", "O=c1oc2c(O)c(O)cc3c(=O)oc4c(O)c(O)cc1c4c23"),
    ("Urolithin A", "Isoflavones & Gut Metabolites", "Gut microbial metabolite of ellagitannins", "O=c1oc2cc(O)ccc2-c2ccc(O)cc12"),
    ("Urolithin B", "Isoflavones & Gut Metabolites", "Monohydroxy urolithin gut metabolite", "O=c1oc2ccccc2-c2ccc(O)cc12"),
    ("Enterodiol", "Isoflavones & Gut Metabolites", "Gut microbial lignan metabolite", "Oc1cccc(CC(CO)C(CO)Cc2cccc(O)c2)c1"),
    ("Enterolactone", "Isoflavones & Gut Metabolites", "Mammalian lignan lactone metabolite", "O=C1OCC(Cc2cccc(O)c2)C1Cc1cccc(O)c1"),
    ("Hydroxytyrosol", "Isoflavones & Gut Metabolites", "Olive oil phenylethanoid", "OCCc1ccc(O)c(O)c1"),
    # --- Stilbenoids (2) ---
    ("Resveratrol", "Stilbenoids", "Core study seen control", "C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O"),
    ("Pterostilbene", "Stilbenoids", "Dimethoxylated resveratrol analogue", "COc1cc(C=Cc2ccc(O)cc2)cc(OC)c1"),
    # --- Curcuminoids & Phenolic Acids (5) ---
    ("Curcumin", "Curcuminoids & Phenolic Acids", "Turmeric diarylheptanoid", "COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)c2)ccc1O"),
    ("Piperine", "Curcuminoids & Phenolic Acids", "Black pepper alkaloid bioavailability enhancer", "O=C(C=CC=Cc1ccc2c(c1)OCO2)N1CCCCC1"),
    ("Caffeic acid", "Curcuminoids & Phenolic Acids", "Hydroxycinnamic acid", "O=C(O)C=Cc1ccc(O)c(O)c1"),
    ("Chlorogenic acid", "Curcuminoids & Phenolic Acids", "Coffee caffeoylquinic ester", "O=C(O)C1(O)CC(O)C(O)C(OC(=O)C=Cc2ccc(O)c(O)c2)C1"),
    ("Rosmarinic acid", "Curcuminoids & Phenolic Acids", "Lamiaceae polyphenol ester", "O=C(O)C(Cc1ccc(O)c(O)c1)OC(=O)C=Cc1ccc(O)c(O)c1"),
    # --- Allium Cysteine Sulfoxides & Precursors (5) ---
    ("Alliin", "Allium Cysteine Sulfoxides", "S-allyl-L-cysteine sulfoxide (allicin precursor)", "C=CCS(=O)CC(N)C(=O)O"),
    ("Isoalliin", "Allium Cysteine Sulfoxides", "S-(1-propenyl)-L-cysteine sulfoxide (onion)", "CC=CS(=O)CC(N)C(=O)O"),
    ("Methiin", "Allium Cysteine Sulfoxides", "S-methyl-L-cysteine sulfoxide", "CS(=O)CC(N)C(=O)O"),
    ("Propiin", "Allium Cysteine Sulfoxides", "S-propyl-L-cysteine sulfoxide", "CCCS(=O)CC(N)C(=O)O"),
    ("S-Allylcysteine", "Allium Cysteine Sulfoxides", "Aged garlic non-sulfoxide precursor (SAC)", "C=CCSCC(N)C(=O)O"),
    # --- Allium Thiosulfinates (7) ---
    ("Allicin", "Allium Thiosulfinates", "Diallyl thiosulfinate (reactive garlic electrophile)", "C=CCSS(=O)CC=C"),
    ("Dimethyl thiosulfinate", "Allium Thiosulfinates", "MMTS (S-methyl methanethiosulfinate)", "CS(=O)SC"),
    ("Dipropyl thiosulfinate", "Allium Thiosulfinates", "PTS (saturated propyl thiosulfinate)", "CCCS(=O)SCCC"),
    ("Allyl methyl thiosulfinate", "Allium Thiosulfinates", "AMTS (S-allyl methanethiosulfinate)", "CS(=O)SCC=C"),
    ("Methyl allyl thiosulfinate", "Allium Thiosulfinates", "S-methyl 2-propene-1-sulfinothioate isomer", "C=CCS(=O)SC"),
    ("Propyl allyl thiosulfinate", "Allium Thiosulfinates", "S-allyl propanethiosulfinate", "CCCS(=O)SCC=C"),
    ("1-Propenyl allyl thiosulfinate", "Allium Thiosulfinates", "Onion/garlic mixed 1-propenyl thiosulfinate", "CC=CS(=O)SCC=C"),
    # --- Allium Downstream Sulfides & Rearrangement Products (5) ---
    ("Diallyl sulfide", "Allium Downstream Sulfides", "DAS (monosulfide thioether, no S-S / S=O)", "C=CCSCC=C"),
    ("Diallyl disulfide", "Allium Downstream Sulfides", "DADS (disulfide, no S=O)", "C=CCSSCC=C"),
    ("Diallyl trisulfide", "Allium Downstream Sulfides", "DATS (polysulfide electrophile)", "C=CCSSSCC=C"),
    ("Ajoene", "Allium Downstream Sulfides", "Allicin rearrangement vinyl disulfide sulfoxide", "C=CCS(=O)CC=CSSCC=C"),
    ("S-Allylmercaptocysteine", "Allium Downstream Sulfides", "SAMC (aged garlic mixed disulfide)", "C=CCSSCC(N)C(=O)O"),
    # --- Cruciferous Isothiocyanates & Indoles (8) ---
    ("Sulforaphane", "Cruciferous ITCs & Indoles", "Core study extreme OOD electrophile", "CS(=O)CCCCN=C=S"),
    ("Iberin", "Cruciferous ITCs & Indoles", "Broccoli/cabbage C3 sulfinyl isothiocyanate", "CS(=O)CCCN=C=S"),
    ("Erucin", "Cruciferous ITCs & Indoles", "Arugula thioether isothiocyanate", "CSCCCCN=C=S"),
    ("PEITC", "Cruciferous ITCs & Indoles", "Phenethyl isothiocyanate (watercress)", "S=C=NCCc1ccccc1"),
    ("AITC", "Cruciferous ITCs & Indoles", "Allyl isothiocyanate (mustard/wasabi)", "C=CCN=C=S"),
    ("Benzyl isothiocyanate", "Cruciferous ITCs & Indoles", "BITC (papaya/garden cress)", "S=C=NCc1ccccc1"),
    ("Indole-3-carbinol", "Cruciferous ITCs & Indoles", "I3C (glucobrassicin hydrolysis product)", "OCc1c[nH]c2ccccc12"),
    ("3,3'-Diindolylmethane", "Cruciferous ITCs & Indoles", "DIM (acid condensation product of I3C)", "c1ccc2[nH]cc(Cc3c[nH]c4ccccc34)c2c1"),
    # --- Alkaloids, Terpenoids, Carotenoids & Specialty (13) ---
    ("Berberine", "Alkaloids, Terpenoids & Specialty", "Isoquinoline alkaloid (Tahoe has chloride hydrate)", "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2"),
    ("Withaferin A", "Alkaloids, Terpenoids & Specialty", "Ashwagandha withanolide lactone", "CC1=C(CO)C(=O)OC(C(C)C2CCC3C2(CCC4C3CC5OC56C4(C=CC(=O)C6O)C)C)C1"),
    ("Ursolic acid", "Alkaloids, Terpenoids & Specialty", "Pentacyclic triterpenoid", "CC1CCC2(CCC3(C(=CCC4C3(CCC5C4(CCC(C5(C)C)O)C)C)C2C1C)C)C(=O)O"),
    ("Carnosic acid", "Alkaloids, Terpenoids & Specialty", "Rosemary abietane diterpene", "CC(C)c1cc2c(c(O)c1O)C1(C(=O)O)CCCC(C)(C)C1CC2"),
    ("Ergothioneine", "Alkaloids, Terpenoids & Specialty", "Mushroom thiol-histidine betaine", "C[N+](C)(C)C(Cc1c[nH]c(=S)[nH]1)C(=O)[O-]"),
    ("Capsaicin", "Alkaloids, Terpenoids & Specialty", "Chili vanilloid amide", "COc1cc(CNC(=O)CCCCC=CC(C)C)ccc1O"),
    ("6-Gingerol", "Alkaloids, Terpenoids & Specialty", "Ginger phenolic ketone", "CCCCCC(O)CC(=O)CCc1ccc(O)c(OC)c1"),
    ("Astaxanthin", "Alkaloids, Terpenoids & Specialty", "Marine xanthophyll carotenoid", "CC1=C(C(CC(O)C1=O)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2=C(C(=O)C(O)CC2(C)C)C)C)C"),
    ("Lutein", "Alkaloids, Terpenoids & Specialty", "Retinal macular xanthophyll", "CC1=C(C(CC(O)C1)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2C(=CC(O)CC2(C)C)C)C)C"),
    ("Zeaxanthin", "Alkaloids, Terpenoids & Specialty", "Symmetrical macular xanthophyll", "CC1=C(C(CC(O)C1)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2=C(C)CC(O)CC2(C)C)C)C"),
    ("Lycopene", "Alkaloids, Terpenoids & Specialty", "Acyclic tomato carotenoid", "CC(C)=CCCC(C)=CC=CC(C)=CC=CC(C)=CC=CC=C(C)C=CC=C(C)C=CC=C(C)CCC=C(C)C"),
    ("Beta-Carotene", "Alkaloids, Terpenoids & Specialty", "Provitamin A carotenoid", "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC=CC=C(C)C=CC=C(C)C=CC2=C(C)CCCC2(C)C)C)C"),
    ("Retinoic acid", "Alkaloids, Terpenoids & Specialty", "Core study seen control (vitamin A metabolite)", "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC(=O)O)C)C"),
]


def prep_mol(smi: str, gen, normalizer):
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() == 0:
        return None
    # Non-isomeric RDKit canonical SMILES of full input
    rdkit_full = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    # Parent organic fragment for chemical-distance / exact-match comparison against salts/hydrates
    mp = m
    try:
        mp = normalizer.normalize(mp)
        mp = rdMolStandardize.FragmentParent(mp)
        Chem.SanitizeMol(mp)
    except Exception:
        mp = m
    rdkit_parent = Chem.MolToSmiles(mp, canonical=True, isomericSmiles=False)
    fp = gen.GetFingerprint(mp)
    mw = round(float(Descriptors.MolWt(m)), 2)
    logp = round(float(Descriptors.MolLogP(m)), 2)
    return rdkit_full, rdkit_parent, fp, mw, logp


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
    tahoe_csv = out_dir / "tahoe_compounds.csv"
    nn_csv = out_dir / "tahoe_nn_baseline.csv"
    if not tahoe_csv.exists() or not nn_csv.exists():
        raise SystemExit(f"Missing {tahoe_csv} or {nn_csv}")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    normalizer = rdMolStandardize.Normalizer()

    # Load within-Tahoe NN yardstick distribution
    nn_vals = []
    with open(nn_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            nn_vals.append(float(r["nearest_neighbour_tanimoto"]))
    nn_vals.sort()
    n_nn = len(nn_vals)

    # Load all 377 SMILES-bearing Tahoe compounds
    train = []
    tahoe_by_parent = {}
    tahoe_by_name = {}
    with open(tahoe_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            name = (r.get("drug") or "").strip()
            smi = (r.get("canonical_smiles") or "").strip()
            tahoe_by_name[name.lower()] = name
            if not smi:
                continue
            p = prep_mol(smi, gen, normalizer)
            if p:
                _, parent_smi, fp, _, _ = p
                train.append({"name": name, "parent": parent_smi, "fp": fp})
                tahoe_by_parent.setdefault(parent_smi, []).append(name)

    rows = []
    failed = []
    for name, cls, note, smi in PANEL:
        p = prep_mol(smi, gen, normalizer)
        if p is None:
            failed.append(name)
            continue
        rdkit_full, rdkit_parent, fp, mw, logp = p
        sims = DataStructs.BulkTanimotoSimilarity(fp, [t["fp"] for t in train])
        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        max_tan = float(sims[best_idx])
        nearest = train[best_idx]["name"]
        below = sum(1 for v in nn_vals if v < max_tan)
        pct = 100.0 * below / n_nn

        parent_hits = tahoe_by_parent.get(rdkit_parent, [])
        name_hit = tahoe_by_name.get(name.lower())
        if parent_hits:
            status = "in_tahoe_exact" if any(h.lower() == name.lower() for h in parent_hits) else "in_tahoe_salt_or_parent"
            matched_tahoe = "; ".join(parent_hits)
        elif name_hit:
            status = "in_tahoe_name"
            matched_tahoe = name_hit
        else:
            status = "absent"
            matched_tahoe = ""

        rows.append({
            "compound": name,
            "class": cls,
            "tahoe_status": status,
            "matched_tahoe_entry": matched_tahoe,
            "max_tanimoto": f"{max_tan:.4f}",
            "pctile_vs_tahoe_nn": f"{pct:.1f}",
            "nearest_tahoe": nearest,
            "mol_wt": f"{mw:.2f}",
            "logp": f"{logp:.2f}",
            "rdkit_canonical_smiles": rdkit_full,
            "notes": note,
        })

    if failed:
        raise SystemExit(f"SMILES parse failed for: {failed}")

    seen_smi = {}
    dups = []
    for r in rows:
        s = r["rdkit_canonical_smiles"]
        if s in seen_smi:
            dups.append((r["compound"], seen_smi[s]))
        else:
            seen_smi[s] = r["compound"]
    if dups:
        raise SystemExit(f"Duplicate canonical SMILES detected: {dups}")

    out_csv = out_dir / "exploratory_nutraceutical_panel.csv"
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    cls_counts = Counter(r["class"] for r in rows)
    status_counts = Counter(r["tahoe_status"] for r in rows)
    print(f"Validated {len(rows)}/{len(PANEL)} unique compounds (0 parse failures, 0 duplicate SMILES) against {len(train)} Tahoe SMILES.")
    print(f"Tahoe status counts: {dict(status_counts)}")
    print("Class counts:")
    for k, v in cls_counts.items():
        print(f"  {k:36s}: {v}")
    print(f"Wrote {out_csv}\n")
    print(f"{'Compound':32s} {'Class':34s} {'Status':24s} {'MaxTan':>6s} {'Pct':>5s} {'Nearest Tahoe':28s} {'MW':>7s} {'LogP':>6s}")
    for r in rows:
        print(
            f"{r['compound']:32s} {r['class'][:33]:34s} {r['tahoe_status']:24s} "
            f"{float(r['max_tanimoto']):6.3f} {float(r['pctile_vs_tahoe_nn']):5.1f} "
            f"{r['nearest_tahoe'][:27]:28s} {float(r['mol_wt']):7.1f} {float(r['logp']):6.2f}"
        )


if __name__ == "__main__":
    main()
