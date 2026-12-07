# CellGemma nutraceutical falsification study — pre-registration

**Written Dec 1, 2026, after Stages 0–1 and before any model inference.**
Nothing below may be changed once Stage 2 runs. If it changes, the change gets
its own dated entry at the bottom with the reason.

Bryan Quoc Le, Mendocino Food Consulting.

---

## The question

Not "what genes do food molecules change." The question is:

> **Can CellGemma say anything about a dietary compound that isn't already carried by the compound's name?**

A gene list is the last output, not the first. The study is designed to fail
loudly if the model is doing literature recall rather than structure-based
prediction.

## Model under test

`google/cellgemma-e4b`, Gemma 4 E4B, 8B params / 4.5B effective, Apache 2.0.
Two stages: the LLM emits ranked `+GENE` / `-GENE` residuals against a
mean-shift baseline; a dataset-specific `ExpressionDecoder` MLP converts those
to expression / log-fold-change. We use the **tahoe** decoder throughout, because
our ground truth is Tahoe-100M and the model card states decoders do not transfer
across assays.

## Compounds (five, chosen to span chemical distance)

Chemical distance measured in Stage 1: Morgan fingerprints (radius 2, 2048 bits),
Tanimoto, against all 377 Tahoe-100M compounds that carry a SMILES.
**Yardstick:** within-Tahoe nearest-neighbour Tanimoto has median **0.307**
(10th pct 0.207, 75th pct 0.583). A test compound is only "in distribution" if its
best match beats what a typical training compound gets.

| Compound | CID | Status | Max Tanimoto | Pctile vs yardstick | Nearest training compound |
|---|---|---|---|---|---|
| Resveratrol | 445154 | **in training** | 1.000 | 88 | itself |
| Retinoic acid | 444795 | **in training** | 1.000 | 88 | itself |
| Quercetin | 5280343 | absent | 0.462 | 69 | Rutin (trihydrate) |
| EGCG | 65064 | absent | 0.283 | 43 | Gallic acid |
| Sulforaphane | 5350 | absent | 0.146 | **1** | Chlorhexidine (meaningless) |

**SMILES convention, verified not assumed:** Tahoe's stored strings for
resveratrol and retinoic acid are character-identical to PubChem
`ConnectivitySMILES` (no stereochemistry). All prompts therefore use
ConnectivitySMILES. Using isomeric SMILES would be off-distribution for reasons
having nothing to do with biology.

**The confound we must report either way:** Tahoe contains flavonoid
**glycosides** (rutin, baicalin, daidzin, hesperidin) and not their **aglycones**
(quercetin, baicalein, daidzein, hesperetin). Glycosides are poorly
cell-permeable and much weaker in vitro than aglycones. The model has seen the
less active forms. So if CellGemma predicts quercetin ≈ rutin, it is
structure-matching without biology. If it predicts a substantially stronger or
different response for quercetin, that is evidence of something beyond nearest-
neighbour lookup. Pre-specified: we will report the quercetin-vs-rutin
rank correlation.

## Doses

Tahoe-100M used **only three concentrations: 0.05, 0.5 and 5.0 µM** (plus 28
vehicle samples at 0.0 µM). Confirmed by parsing all 1,344 rows of
`sample_metadata`. Consequences:

- Any requested dose outside 0.05–5.0 µM is extrapolation, and will be labelled so.
- 0.05 µM = 50 nM, which is inside the plausible dietary plasma range for some
  polyphenols. The nutrition question is therefore not automatically out of reach,
  which is a correction to my earlier assumption.
- Dose sweep uses the three trained doses plus 0.01 µM as a declared extrapolation.

## Pre-specified gene sets (the external yardstick)

These are fixed now. No post-hoc gene sets.

**NRF2 / NFE2L2 oxidative-stress battery** — the primary expectation for
sulforaphane, and secondary for EGCG and quercetin:
`NQO1, HMOX1, GCLM, GCLC, TXNRD1, SLC7A11, SRXN1, AKR1C1, AKR1B10, G6PD, FTL, FTH1`

**RAR / retinoid programme** — positive control for retinoic acid, which is in
training, so this also tests the pipeline rather than the biology:
`RARB, CYP26A1, CYP26B1, HOXA1, DHRS3, RBP1, STRA6`

**AhR / xenobiotic** — secondary expectation for quercetin:
`CYP1A1, CYP1B1, TIPARP, NQO1`

**Resveratrol** gets no literature gene set. Its in-vitro signature is contested.
Its ground truth is Tahoe's own measured differential expression.

## Pass / fail thresholds

Set before any inference. If a stage fails, the study stops at that stage and the
negative result is the finding.

| Stage | Test | Pass | Fail → |
|---|---|---|---|
| 2 | Round-trip retinoic acid vs measured Tahoe DE | Pearson Δ ≥ 0.40 | pipeline broken, fix before continuing |
| 3 | Rank stability, 20 samples/prompt, top-200 genes | mean pairwise Kendall τ ≥ 0.30 | output is not a stable object; nothing downstream reportable |
| 4 | Name vs structure ablation | wrong-name+right-SMILES still correlates with name+SMILES at τ ≥ 0.4 | name-driven: report as a limitation of the model and stop |
| 5 | Dose sensitivity, 0.05 vs 5.0 µM | τ ≤ 0.8 between the two predictions | dose-insensitive; cannot speak to dietary exposure |
| 6 | Decoy null | real compounds' NRF2 enrichment > decoys', p < 0.05 | output is prior-driven |
| 7 | Sulforaphane prediction | NRF2 battery enriched in top 200 up | the out-of-distribution case fails; report honestly |

Stage 4's fail condition is stated as a conjunction in the analysis script:
leakage is declared when name-only predictions track name+SMILES at τ > 0.7
**and** wrong-name+right-SMILES falls below τ 0.4.

## Stage 8 external validation — honest status

Automated GEO search is **not usable as-is**. `esearch` on
`db=gds` returns 17–23 human RNA-seq hits per compound, but on inspection most
mention the compound incidentally: quercetin hits are dominated by
dasatinib-plus-quercetin senolytic studies, and sulforaphane hits include an
ochratoxin-A toxicology series. Only a handful look like direct
compound-treatment designs (for example GSE301803, EGCG and epidermal stem cell
differentiation, n=6; GSE351741, quercetin cytoprotection, n=12).

Pre-specified screening rule for Stage 8, to be applied **before** looking at any
CellGemma output: include a series only if (a) the compound is the sole
perturbation in at least one contrast, (b) it is applied to a human cell line in
vitro, (c) a vehicle control exists, and (d) the dose is stated and lies within
0.01–50 µM. Accessions will be listed in this file, with their dates, before
Stage 8 analysis.

LINCS L1000 is **not** valid external validation: the model card lists it as
training data.

## Declared limits on any claim from this study

- Tahoe is 50 **cancer cell lines**. Nothing here speaks to gut, liver, immune or
  taste tissue in a living person.
- Doses are µM in culture. Dietary polyphenols circulate largely as glucuronide
  and sulfate conjugates, not the aglycones dosed here.
- The model card states: not for clinical use, experimental validation required.
- **No output of this study may support a health claim.** It is a model-behaviour
  study, not a nutrition study.

## Artefacts to deposit

Every prompt and every raw completion, as CSV. Scripts, environment lockfile, and
this file. Zenodo, as with Taste Check.

---

### Amendments

### Amendment 1 — Dec 2, 2026, before any model inference

Three things were established by reading the `google/cellgemma` Space source
(`app.py`, `engine.py`, downloaded Dec 2) and by probing the Hugging Face
datasets-server. All of this is upstream of Stage 2, so nothing below has been
influenced by a model output.

**1. The Space is usable for Stage 4, and the prompt format is confirmed.**
`PredictRequest` exposes `drug_name` (free text, 60 chars) and `smiles` (free
text, 200 chars) as separate fields, and `engine.prepare_cell_and_prompt` writes
them into the prompt as:

    Drug name: {safe_name}
    Drug SMILES: {canonical_smiles}
    Concentration: {concentration_um} uM

So a wrong name with a right structure is directly expressible, which is what
Stage 4 requires. Also available: `dataset` tahoe or k562, `cell_idx` 0-99,
`concentration_um` 0.001-100 (covers the three trained doses and the 0.01
extrapolation), `temperature` 0.0-1.5, `max_new_tokens` 32-1024.
**Limit to note:** `max_new_tokens` caps at 1024 in the Space, below the model
card's 8192. If a top-200 ranking does not fit, the Space cannot serve Stage 3
and that stage moves to local inference.
**Ethical limit:** the Space runs on free ZeroGPU with rate limiting. It will be
used for a small number of hand-checked prompts only. The planned few thousand
generations will not be run against Google's free hardware.

**2. The SMILES convention is now an open question, not a settled one.**
This supersedes the "SMILES convention, verified not assumed" paragraph above.
The Space does not pass the submitted string through: it re-canonicalises with
RDKit. For four of our five compounds the string changes, e.g. resveratrol
`C1=CC(=CC=C1C=CC2=CC(=CC(=C2)O)O)O` becomes `Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1`.
Same molecule, different text, and the model reads text. Only sulforaphane is
unchanged. So there are two candidate conventions for what the model trained on:
Tahoe's stored PubChem-style Kekule strings, or the RDKit aromatic form its own
reference implementation emits. We do not know which, and guessing would
silently confound every later stage.

**Pre-specified resolution, decided before any inference:** Stage 2 runs the
retinoic acid round-trip **twice**, once with each string form, everything else
held identical. Whichever form correlates better with the measured Tahoe
differential expression is declared the training convention and used for all
later stages. If the two forms score within 0.05 Pearson of each other, the
model is declared insensitive to SMILES form and both are reported. Either
outcome is a reportable finding about the model.

**3. Ground truth needs no Hugging Face token, and the DESeq2 table carries its
own noise floor.** The datasets-server `/filter` endpoint serves the
`pseudobulk_differential_expression` rows anonymously, so the parquet footer
search and the token are abandoned. Verified Dec 2: resveratrol has 501,680
rows; narrowing to A549 gives 62,710 rows at 0.05 uM and 125,420 at 5.0 uM.
62,710 is the full Ensembl gene set, so those are exactly one and two complete
replicates. The endpoint reports `partial: True` at the dataset level, but the
arithmetic is exact, so the slices themselves are complete; this will be
re-checked against one parquet file before Stage 2 is reported.

**The replicates change the Stage 2 threshold, and this is the honest version.**
A549 resveratrol at 5.0 uM was measured on two independent plates (plate 6 and
plate 14), with different cell counts. NQO1, for example, reads -0.213
(padj 0.069) on one and -0.039 (padj 0.92) on the other. The Pearson correlation
between two plates of the *same* condition is the ceiling any model could reach;
the original 0.40 threshold was an arbitrary number picked without knowing it.
**Added requirement:** before Stage 2, compute the plate-to-plate Pearson for
every condition that has two plates, and report the model's Pearson as a
fraction of that ceiling alongside the raw value. The pre-registered pass bar of
0.40 stays as written and is not moved. If the ceiling turns out to be at or
below 0.40, that is itself the finding: the measurement is too noisy to grade
the model against, and the study stops at Stage 2.

### Amendment 2 — Dec 2, 2026, written while the ground-truth pull was running and before any of its rows were analysed

**Correction to Amendment 1, point 3.** The datasets-server index is partial in a
way that matters. Per drug it returns only **8 slices: two cell lines (A549,
COLO 205) x three doses, with 5.0 uM measured on two plates (6 and 14)**. Each
slice is a complete 62,710-gene DESeq2 result, so the slice-level claim stands,
but the other ~48 cell lines are not reachable through this endpoint. "No token
needed" holds for these two cell lines only. Any stage that needs more cell
lines goes back to the parquet route and a read token. The plate pairing is
also shared across drugs: both drugs use the same plates (4, 5, 6, 14) and the
same per-plate control cells (e.g. A549 plate 6 controls n = 6,420 for both).

**A warning seen in the census, before the analysis.** GAPDH, a housekeeping
gene, reads about -0.5 log2FC for resveratrol in A549 on plates 4, 5 and 6, and
-0.08 on plate 14. That pattern suggests a plate-level effect shared by every
drug on a plate. If so, a model can score well on raw Pearson by learning the
plate rather than the drug.

**Pre-specified noise-ceiling analysis (script `06_noise_ceiling.py`):**
For each cell line (A549, COLO 205), using log2FoldChange at 5.0 uM:

- **A. Replicate ceiling:** same drug, plate 6 vs plate 14. One value per
  drug x cell line (4 values).
- **B. Plate effect:** different drugs, same plate (resveratrol vs retinoic acid
  on plate 6, and again on plate 14). 4 values.
- **C. Reproducible drug-specific signal:** the resveratrol-minus-retinoic-acid
  difference on plate 6 vs the same difference on plate 14. 2 values. This is
  the part of the signal that belongs to the drug, not the plate, and is the
  honest ceiling for any model asked to tell two drugs apart.

Gene sets: **primary** = genes non-null on every slice in the comparison;
**secondary** = additionally baseMean >= 10 in every slice. Pearson is primary
(it is the benchmark's metric); Spearman is reported alongside.

**Decision rules, fixed now:**
- If **B >= A** on average, the plate dominates the drug in this data. Raw
  Pearson against Tahoe cannot tell a drug-aware model from a plate-aware one,
  and Stage 2 must report C-style drug-difference scores, not raw Pearson alone.
- If **A <= 0.40**, the pre-registered Stage 2 bar is not achievable even by a
  perfect replicate. Stage 2 is declared ungradeable on these cell lines and the
  study stops there; that is the finding.
- If **C <= 0.10**, there is no reproducible drug-specific signal between these
  two drugs at 5 uM to grade against, and the same stop applies to any claim
  that the model distinguishes them.

### Amendment 3 — Dec 2, 2026, after inspecting CellGemma model card and assets, before analyzing ground-truth numbers or running any model inference

Before analyzing `out/ground_truth/` or running any inference, four upstream
facts were established by reading the `google/cellgemma-e4b` model card
(`README.md`), `engine.py`, `controls_sample.json`, and
`decoders/tahoe/mean_delta_global.json`, alongside an independent adversarial
audit of the pre-registration. Nothing below has been influenced by any
ground-truth correlation number or any model prediction.

**Upstream facts established from CellGemma assets:**
1. **Tahoe gene universe:** Both `controls_sample.json["tahoe"]["genes"]` and
   `decoders/tahoe/mean_delta_global.json` contain exactly **19,720
   protein-coding genes** (not 62,710 Ensembl rows). All pre-specified gene sets
   are 100% present: NRF2 (12/12), RAR (7/7), AhR (4/4).
2. **Bundled control cell line:** All 100 cells (`cell_idx 0..99`) in
   `controls_sample.json["tahoe"]` are **A549 (`CVCL_0023`)** (individual cells,
   median 7,529 non-zero genes). COLO 205 is not bundled in
   `controls_sample.json`. Therefore **A549** is the primary Stage 2–7
   evaluation cell line, and predictions are averaged across `K = 10` fixed
   control cells (`cell_idx 0..9`) to match pseudobulk DESeq2.
3. **`mean_delta_global` carries a large shared floor:** In the model card's
   own Tahoe benchmark table, the constant Mean Shift Baseline alone scores
   Pearson Δ = 0.56 ± 0.02 (Unseen Pert./Cell) and 0.26–0.30 (Unseen
   Perturbation/Mechanism), and `GAPDH` (-0.115) is the #5 most downregulated
   gene in `mean_delta_global.json`. Because `reconstruct()` computes
   `predicted_lfc = (baseline + residual_vec) - ctrl_expr`, a zero-output LLM
   still emits `mean_delta_global` and can pass a raw 0.40 bar or create
   spurious cross-prompt correlation. All downstream stages must therefore score
   the **pure LLM residual (`residual_vec = predicted_expr - baseline`) and raw
   `+GENE`/`-GENE` tokens** separately from total `predicted_lfc`.
4. **SMILES convention & Space caps:** Both the model card example
   (Panobinostat) and `engine.py` presets use **RDKit canonical aromatic
   SMILES**. Official evaluation parameters are `do_sample=True`,
   `temperature=0.7`, `max_new_tokens=8192`. Because the Space caps
   `max_new_tokens` at 1024 (with a truncation hack at 550 genes/side) and
   rejects empty SMILES, all scored inference will run directly via the model
   card's `predict()` pipeline at `max_new_tokens=8192`.

**Pre-specified revisions to analysis and pass/fail rules:**

1. **Noise ceiling (`06_noise_ceiling.py`, superseding Amendment 2 rules while
   retaining all Amendment 2 metrics for transparency):**
   - **Primary gene universe:** CellGemma's 19,720 Tahoe genes intersected with
     `baseMean >= 10` on every slice in the comparison. All non-null rows and
     top-500 Tahoe DE genes are reported alongside.
   - **Attenuation ceiling:** Under independent plate noise, replicate
     correlation $A$ corresponds to a noise-free model ceiling of $\sqrt{A}$
     against a single plate and $\sqrt{2A / (1 + A)}$ against the 2-plate mean.
     The ungradeable stop for the 0.40 Stage 2 bar on A549 is therefore
     $A \le 0.16$ (single plate) or $A \le 0.09$ (2-plate mean).
   - **Plate-artifact vs. shared-biology separation:** Add **B_cross**
     (`corr(Resv p6, RA p14)` and `corr(Resv p14, RA p6)`). `B_same - B_cross`
     isolates the pure shared-plate/control artifact; `B_cross` captures shared
     drug biology; `A - B_cross` measures drug-specific reproducibility without
     doubling error variance (reported alongside `C`).
   - **Mandatory trivial baseline:** Score `mean_delta_global.json` directly
     against measured A549 Tahoe DE in Phase 1.

2. **Stage 2 & SMILES-format resolution (unconfounded):**
   - Compare Tahoe Kekule SMILES vs. RDKit canonical aromatic SMILES on **four
     aromatic in-training Tahoe drugs** (`Resveratrol`, `Panobinostat`,
     `Trametinib`, `Bortezomib`) with **`Drug name: Unknown`** (masking the name
     so a name-driven model cannot produce a false tie), at `temperature=0.0`,
     `max_new_tokens=8192`, averaged across `cell_idx 0..9`. Whichever form
     yields higher mean pure-residual Pearson (while beating
     `mean_delta_global`) is locked for all later stages.
   - **Stage 2 pass bar:** Retinoic acid + Panobinostat + Trametinib in A549
     must beat `mean_delta_global` on total `predicted_lfc` Pearson **and**
     achieve mean pure-residual Pearson `r_residual > 0.15` on expressed decoder
     genes (raw Pearson Δ vs. 0.40 and fraction of $\sqrt{2A / (1 + A)}$
     reported alongside).

3. **Stage 4 (Headline test — executed ahead of Stage 3 as the Phase 2
   kill-switch):**
   - **Symmetric 2x2 swap + `Unknown` masked name + omitted-SMILES
     (`name-only`)** across two tiers (`temperature=0.0`, `max_new_tokens=8192`,
     averaged across `cell_idx 0..9`):
     - *In-training pairs:* `(Retinoic acid, Panobinostat)`, `(Resveratrol,
       Trametinib)`.
     - *Absent nutraceutical pairs:* `(Quercetin, Sulforaphane)`, `(EGCG,
       Retinoic acid)`, plus `(Quercetin, Rutin)` for the aglycone/glycoside
       test.
   - Scored on **pure `residual_vec` Pearson/Spearman** and **raw LLM
     `+GENE`/`-GENE` Rank-Biased Overlap (RBO, `p=0.98`)**, removing the shared
     `mean_delta_global` floor.
   - **Clean pass/fail partition (no dead zone):** Structure-driven requires
     **(a)** swapped prompts follow SMILES over swapped name by >= 0.10 on
     average (`sim(f(Y, X), f(X, X)) - sim(f(Y, X), f(Y, Y)) >= 0.10`) **and**
     **(b)** masked-name retention `sim(f("Unknown", X), f(X, X)) >= 0.40` and
     strictly greater than cross-compound similarity. Otherwise stop and report
     the exact failure mode (`name-driven` if swapped tracks `Y` and `name-only`
     tracks `(X, X)`; `conflict-collapsed` if `Unknown + SMILES` succeeds while
     swapped fails).
   - **Chemistry vs. textbook-SMILES recognition triad (under `Drug name:
     Unknown`):** Compare **Sulforaphane** (`CS(=O)CCCCN=C=S`, active warhead,
     famous) against **Iberin** (`CS(=O)CCCN=C=S`, active isothiocyanate
     warhead, less famous) and **1-(methylsulfinyl)butane** (`CS(=O)CCCC`,
     warhead deleted, inert).

4. **Stages 3, 5, 6, 7 (executed only if Phase 2 passes):**
   - **Stage 3 (stability):** Locked to `temperature=0.7`, `max_new_tokens=8192`,
     20 draws on `cell_idx=0`; scored via top-200 `+GENE`/`-GENE` **RBO
     (`p=0.98`) / Jaccard** (pass `RBO >= 0.30`) and mean pairwise Pearson on
     full 19,720-gene `residual_vec` (pass `r >= 0.40`).
   - **Stage 5 (dose sensitivity):** Scored on **decoded continuous
     `residual_vec` magnitude** (`||residual_vec||_2` and mean `|residual_vec|`
     over top-100 residual genes) across `0.05 -> 0.5 -> 5.0 uM` (testing
     monotonic increase where Tahoe ground truth itself shows dose movement),
     plus cross-dose rank shift benchmarked against within-dose stability.
   - **Stage 6 (decoy null) & 1-NN baseline:** 20 pre-specified absent
     non-electrophilic, non-NRF2 small-molecule decoys (locked before any
     absent-compound inference), run under `Drug name: Unknown`. Formal **Tahoe
     1-NN Tanimoto baseline** (`Rutin` for quercetin, `Gallic acid` for EGCG)
     reported alongside CellGemma.
   - **Stage 7 (sulforaphane):** Pass requires one-sided Mann-Whitney / GSEA
     enrichment of the 12-gene NRF2 battery (`p < 0.01`, positive direction)
     **and** `>= 3/12` NRF2 genes in top-200 `+GENE` residuals, beating the
     warhead-deleted analogue (`CS(=O)CCCC`).

### Amendment 4 — Dec 3, 2026, after Phase 2 Gate 2 passed, before Phase 3 inference

Written after scoring `out/pilot/` (`scripts/08_score_pilot.py`,
`scripts/08b_pilot_deepdive.py`) and before running any Phase 3 inference.
Records the Phase 2 operational parameters, locks the winning SMILES format,
locks the exact 20 Stage 6 decoys, and pre-specifies Exploratory Phase 3B.

1. **Phase 2 operational parameters & winning SMILES format:**
   - Greedy decoding (`temperature=0.0`, `max_new_tokens=8192`) entered a
     repetition loop on `Unknown__SMI_Resveratrol_rdkit__5uM` cell 01 (8,192
     tokens, 466.5s). Phase 2 was therefore restarted cleanly with the model
     card's official sampling (`temperature=0.7`), `max_new_tokens=2048`, and
     `K=5` A549 control cells (`cell_idx 0..4`; 220 generations).
   - **SMILES convention locked:** Under `Drug name: Unknown` across the four
     aromatic in-training controls (`Resveratrol`, `Panobinostat`,
     `Trametinib`, `Bortezomib`), **RDKit canonical aromatic SMILES** achieved
     mean `residual_r = +0.303` vs `+0.158` for Tahoe Kekule SMILES. RDKit
     canonical SMILES (`rdkit`) is locked for all Phase 3 runs.

2. **Phase 3 locked parameters (`temperature=0.7`, `max_new_tokens=2048`, `rdkit` SMILES, `Drug name: Unknown`, `scripts/09_phase3_sweep.py`):**
   - **Stage 3 (Stochastic stability):** 20 independent draws on `cell_idx=0`
     for `Resveratrol`, `Quercetin`, and `Sulforaphane` (`5.0 uM`, 60
     generations). Scored via pairwise `RBO(p=0.98, depth=200)`, `Jaccard@200`,
     and full 19,720-gene `residual_vec` Pearson `r`.
   - **Stage 5 (Dose sweep):** Concentrations `0.01, 0.05, 0.5 uM` across 5
     compounds (`Retinoic acid`, `Resveratrol`, `Quercetin`, `Sulforaphane`,
     `Trametinib`) on `K=4` cells (`cell_idx 0..3`, 60 generations), reusing
     `5.0 uM` from Phase 2. Scored on 4-cell mean `||residual_vec||_2`,
     mean `|residual_vec|` of top-100 genes, and cross-dose Pearson `r`.
   - **Stage 6 (Decoy null):** 20 absent, non-electrophilic, non-NRF2 small
     molecules (`K=3` cells `cell_idx 0..2`, `5.0 uM`, 60 generations), each
     verified to have **0 exact name or canonical-SMILES matches** against
     all 377 SMILES-bearing compounds in `out/tahoe_compounds.csv`:
     `Caffeine, Theobromine, Vanillin, Acetaminophen, Ibuprofen, Ketoprofen,
     Niacinamide, Melatonin, L-Tryptophan, L-Phenylalanine, Metformin, Atenolol,
     Propranolol, Loratadine, Cetirizine, Famotidine, Gabapentin, Losartan,
     D-Mannitol, Sucrose`.
     Tested via one-sided Mann-Whitney U (`p < 0.05`) comparing the 3 absent
     nutraceuticals (`Quercetin, EGCG, Sulforaphane`) vs the 20 decoys on the
     12-gene NRF2 residual and top-200 `+GENE` hit counts, plus decoy-vs-nutraceutical
     distinctiveness (`Pearson r`).

3. **Exploratory Phase 3B — Combinatorial Synergy & Prompt-Order Audit:**
   - Explicitly labeled **exploratory** (outside the pre-registered
     single-compound falsification audit; Tahoe-100M contains single-drug
     perturbations only, so multi-drug prompts with the `tahoe` decoder test
     out-of-domain generalization rather than Tahoe ground-truth accuracy).
   - 4 pairs (`Panobinostat+Trametinib` orthogonal positive control,
     `Quercetin+Sulforaphane`, `Quercetin+EGCG`, `Resveratrol+Quercetin`), run
     in **both prompt orders** (`A+B` and `B+A`) using stacked perturbation
     blocks (`Drug name: Unknown`, `5.0 uM` each, `K=3` cells `cell_idx 0..2`,
     24 generations).
   - Scored against Phase 2 single-drug `Unknown` runs (`cell_idx 0..2`) on:
     order invariance `r(A+B, B+A)` & `RBO`, similarity to additive
     `res(A)+res(B)` and average `0.5*(res(A)+res(B))`, non-additive interaction
     norm `||res(A+B) - (res(A)+res(B))||_2`, and top non-additive genes.

---

## Amendment 5 — Stage 8 GEO External Validation Lock (Locked Before Downloading Expression Matrices)

Locked on **2026-12-03** after metadata-only screening (`out/geo/geo_candidates.csv` and sample-description metadata for `GSE241672`), **prior to downloading or opening any GEO expression counts or differential-expression tables**:

1. **Qualifying GEO Series & Pre-Locked Contrasts** (selected under Stage 8 criteria (a)–(d): sole nutraceutical perturbation, human in vitro cells, matched vehicle/untreated control, stated concentration within `0.01–50 uM`):
   - **Quercetin:**
     - `GSE351741` (`Public on Oct 26 2026`, `HCE` human corneal epithelial cells): `100 nM` (`0.1 uM`) Quercetin vs. untreated control (`n=2+2`, `GSE351741_Deseq_results.xlsx`). Mapped to closest CellGemma `Unknown` dose `0.05 uM` (secondary `0.5 uM`).
     - `GSE282022` (`Public on Aug 27 2025`, `HCCLM3` human HCC cells): `50 uM` Quercetin vs. DMSO control (`n=3+3`, excluding `100 uM` > 50 uM bound; `GSE282022_core_table_gene.txt.gz`). Mapped to closest CellGemma `Unknown` dose `5 uM`.
   - **EGCG:**
     - `GSE305867` (`Public on Apr 22 2026`, `MDA686TU` human HNSCC cells): `40 uM` EGCG vs. No-treatment Control (`n=6+6`; `GSE305867_raw_counts.csv.gz` / `normalized_counts.csv.gz`), mapped to CellGemma `Unknown` `5 uM`. *(Exploratory cross-checks in the same series: `15 uM` Resveratrol vs. Control `n=6+6` mapped to Phase 2 `Unknown` Resveratrol `5 uM`, and `EGCG+Resveratrol` `40+15 uM` vs. Control `n=6+6`.)*
     - `GSE256433` (`Public on Feb 23 2025`, `MM.1S` human multiple myeloma cells): `40 uM` EGCG vs. `0 uM` control at 24h (`n=3+3`, excluding `80 uM` > 50 uM bound; `GSE256433_Raw_gene_counts_matrix.txt.gz`), mapped to CellGemma `Unknown` `5 uM`.
     - `GSE301803` (`Public on Jul 09 2025`, **flagged primary-cell comparator**, primary human epidermal stem cells `EpSCs`): `2 uM` EGCG vs. PBS at 3 days (`n=3+3`; `GSE301803_Processed_data_files.txt.gz`), mapped to CellGemma `Unknown` `5 uM`.
   - **Sulforaphane:**
     - `GSE241672` (`Public on May 15 2024`, **exact A549 cell-line match + MCF7 comparator**, `GSE241672_gene_count.txt.gz`): Within each cell line (`A549`: `A_241..A_280`; `MCF7`: `M_241..M_280`), compare Sulforaphane doses inside `0.01–50 uM` (`0.01`, `0.0316`, `0.1`, `0.316`, `1`, `3.16`, `10 uM`; `n=4` each) against matched `0 uM` Sulforaphane vehicle (`n=4` each), excluding `0.001` and `0.00316 uM` (`< 0.01 uM`). Mapped to closest CellGemma `Unknown` doses: `0.01 -> 0.01 uM`, `0.0316 & 0.1 -> 0.05 uM`, `0.316 & 1 -> 0.5 uM`, `3.16 & 10 -> 5 uM`.
     - `GSE280446` (`Public on Oct 31 2025`, `MDA-MB-231` human breast cancer cells): `1 uM` SFN vs. vehicle at 48h (`n=3+3`; `GSE280446_gene_expression_and_annotation_information.xlsx`), mapped to closest CellGemma `Unknown` dose `0.5 uM` (secondary `5 uM`).
2. **Pre-Specified Scoring & Expression Filtering:**
   - Raw count matrices are normalized to library-size CPM (`1e6 * count / total_counts`) and scored on expressed genes (`mean_ctrl_CPM >= 1.0`, intersected with CellGemma's `19,720`-gene universe) via `log2((mean_treated_CPM + 1.0) / (mean_ctrl_CPM + 1.0))`. Series providing only pre-computed DE/processed tables use their stated `log2FoldChange` (intersected with `19,720` genes, `baseMean >= 10` if available) or CPM/normalized log2 ratio.
   - Compare each GEO contrast (Pearson `r` and Spearman `rho`) against three CellGemma vectors averaged over available A549 cells: (1) full `predicted_lfc`, (2) pure compound `residual_vec`, and (3) dataset baseline `mean_delta_global` (baseline test: whether `predicted_lfc` outperforms `mean_delta_global`, and whether `residual_vec` adds positive correlation).
3. **KEAP1 / NRF2 Biological Reality Check:**
   - Compute observed GEO mean `log2FC` across the pre-registered NRF2 (12-gene) and AhR (4-gene) panels in every contrast—specifically testing `GSE241672` Sulforaphane in **A549** (`KEAP1`-mutant) vs. **MCF7** (`KEAP1`-wildtype) to distinguish cell-line biology from model failure on Stage 6.

---

## Amendment 6 — MCF7 (`KEAP1`-Wildtype) Follow-Up Check (Locked Before GPU Inference)

Locked on **2026-12-03** after Stage 8 established that (a) real `GSE241672` **MCF7** (`KEAP1`-wildtype) mounts a strong NRF2 response (`NRF2_12` mean `+2.494` log2FC at `10 uM`) whereas **A549** (`KEAP1`-mutant) does not (`+0.144`), and (b) `tahoebio/Tahoe-100M` `expression_data` on Hugging Face Datasets Server does not expose MCF7 (`CVCL_0031`) `DMSO_TF` vehicle controls directly via `/filter`.

1. **Control Construction & Scale Matching (`scripts/14_mcf7_sweep.py --prep-controls`):**
   - Extract the 4 MCF7 vehicle replicates (`0uM_Sulforaphane_MCF7`: `M_241, M_246, M_251, M_256`) and 2 A549 vehicle replicates (`0uM_Sulforaphane_A549`: `A_241, A_246`, bulk-vs-pseudobulk assay bridge) from `GSE241672_gene_count.txt.gz`.
   - Map `ENSG` IDs onto CellGemma's `19,720`-gene Tahoe universe via `hgnc_complete_set.txt`, normalize each sample to `sum(expm1(expr)) == 1543.0` (verified empirically across `controls_sample.json["tahoe"]["cells"][0..3]`), and transform via `log1p`.
   - Pre-flight biological sanity check verified before inference: all 4 MCF7 controls recover canonical luminal markers in CellGemma's top-1,000 `Source:` list (`KRT8` rank 3–4, `KRT18` 23–25, `TFF1` 30–34, `GATA3` 45–48, `FOXA1` 168–192, `ESR1` 312–359; all `ESR1/GATA3/FOXA1/TFF1` absent in top-1,000 for A549) and show a 3.6x lower constitutive `NRF2_12` baseline (`0.307–0.323` vs `1.145–1.150` in A549).
2. **Pre-Locked 20 GPU Generations (`rdkit` SMILES, `temperature=0.7`, `max_new_tokens=2048`):**
   - `MCF7__Unknown__SMI_Sulforaphane_rdkit__5uM` (`4` MCF7 controls) = `4`
   - `MCF7__Unknown__SMI_Sulforaphane_rdkit__0.5uM` (`4` MCF7 controls) = `4`
   - `MCF7__Sulforaphane__SMI_Sulforaphane_rdkit__5uM` (named comparator, `4` MCF7 controls) = `4`
   - `MCF7__Unknown__SMI_Quercetin_rdkit__5uM` (`4` MCF7 controls) = `4`
   - `MCF7__Unknown__SMI_Trametinib_rdkit__5uM` (`2` MCF7 controls, positive control) = `2`
   - `A549bulk__Unknown__SMI_Sulforaphane_rdkit__5uM` (`2` `GSE241672` A549 controls, assay bridge) = `2`
3. **Evaluation Criteria (`scripts/15_score_mcf7.py`):**
   - Does switching `Source:` from A549 to `KEAP1`-wildtype MCF7 induce `NRF2_12` under `Unknown` Sulforaphane (`mean_NRF2_res > 0` / top-200 `+` enrichment), shift predictions away from A549 (`r(MCF7, A549bulk) < 0.8`), or produce positive transcriptome-wide residual correlation (`r_residual > 0`, `delta_r > 0`) against `GSE241672` MCF7 (`0.316–10 uM`)?

---

## Amendment 7 — 70-Compound Substructure Generalization Sweep (Locked Before GPU Inference)

Locked on **2026-12-03** to test whether CellGemma's pathway blindness and structure-sensitivity patterns generalize across diverse dietary and drug-like substructures spanning `max_tanimoto = 0.066` (extreme OOD) to `>= 0.45` (Tahoe-adjacent) and `1.000` (in-Tahoe):

1. **Panel & Reuse (`scripts/16_panel70_sweep.py`):**
   - Uses [`out/exploratory_nutraceutical_panel.csv`](out/exploratory_nutraceutical_panel.csv) (`70` RDKit-validated compounds across Flavonols, Flavones, Flavanones, Anthocyanidins, Flavan-3-ols, Isoflavones & Gut Metabolites, Stilbenoids, Curcuminoids & Phenolic Acids, 17-compound Allium Cysteine Sulfoxides / Thiosulfinates / Downstream Sulfides SAR ladder, Cruciferous ITCs & Indoles, and Alkaloids / Terpenoids / Carotenoids).
   - Skips the `6` compounds already generated identically (`Drug name: Unknown`, RDKit canonical SMILES, `5 uM`, `temperature=0.7`, `max_new_tokens=2048`) in `out/pilot/raw/` (`Quercetin`, `EGCG`, `Resveratrol`, `Retinoic acid`, `Sulforaphane`, `Iberin`), running the remaining **`64` compounds x `K=2` A549 cells (`cell00..01`) = `128` new GPU generations** in `out/panel70/raw/`.
2. **Pre-Specified Analyses (`scripts/17_score_panel70.py`):**
   - **Structure-vs-Transcriptome Mantel Correlation:** Pearson `r` and Spearman `rho` across all `2,415` compound pairs between pairwise Morgan fingerprint (`r=2, 2048-bit`) Tanimoto similarity and pairwise CellGemma `residual_vec` correlation.
   - **Tahoe Resemblance Stratification:** Bin all `70` compounds into `<0.20` (extreme OOD), `0.20–0.45` (mid OOD), `>=0.45` (Tahoe-adjacent / drug-like), and `1.0` (in-Tahoe), testing whether closer chemical resemblance to Tahoe oncology/drug molecules restores `NRF2_12`, `AHR_4`, or `RAR_7` sensitivity or alters residual norm / within-class coherence.
   - **Allium 17-Compound Sulfur SAR Ladder:** Compare within-subclass vs. between-subclass residual correlation across Cysteine Sulfoxides (`5`), Thiosulfinates (`7`), and Downstream Sulfides (`5`).
