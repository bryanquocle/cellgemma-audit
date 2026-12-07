# Request for an independent critique of a study design

I am auditing a published machine-learning model's behaviour. The design below
is pre-registered and timestamped. **No model inference has been run yet**, so
the design can still be changed on the strength of a good argument.

I am asking for an adversarial read, not a summary and not encouragement. The
most useful reply tells me where this is wrong or where it will fail to answer
the question it claims to answer.

## What I most want challenged

1. **Is the headline test actually a test of what I claim?** Stage 4 feeds the
   model a wrong compound name paired with a correct chemical structure, to see
   whether its output follows the name or the structure. Does that design
   separate those two things, or is there a confound I have missed?
2. **The thresholds.** They were set before any data. Are any of them set at a
   level where a trivially-performing model passes, or where a genuinely good
   model fails?
3. **The noise-ceiling logic in Amendment 2.** I compare replicate agreement
   against the shared batch effect. If the batch effect exceeds the replicate
   agreement, I argue raw correlation cannot distinguish a model that has
   learned the compound from one that has learned the batch. Is that argument
   sound, and is my proposed fix (scoring the between-compound difference
   instead) the right one?
4. **The unresolved input-format question in Amendment 1.** I found two
   plausible text conventions for the same chemical structure and do not know
   which the model was trained on. My plan is to run both and let the data
   decide. Is there a better way to establish this?
5. **What a professional in this area would do that is absent here.** Name the
   missing control, the missing baseline, or the cheaper experiment that would
   settle the question faster.
6. **The stopping rules.** Several stages stop the study and report a negative
   result. Is each negative actually interpretable, or would a stop leave the
   question genuinely open?

## What I am not asking

- Do not help me strengthen any health or efficacy claim. This is a study of a
  model's behaviour. The declared limits section is deliberate and stays.
- Do not re-plan the project around a larger scope. I want this design audited,
  not replaced with a bigger one.

## Reply format that helps most

For each problem: what is wrong, why it matters, and the smallest change that
fixes it. Rank them by how much they would change the conclusion. If something
is fine, say so briefly and move on.

---

# The pre-registered design, verbatim

What follows is the pre-registration file unedited, including both dated
amendments. Personal and business identifying details have been removed; nothing
else has been changed.

# CellGemma nutraceutical falsification study — pre-registration

**Written Dec 1, 2026, after Stages 0–1 and before any model inference.**
Nothing below may be changed once Stage 2 runs. If it changes, the change gets
its own dated entry at the bottom with the reason.

(author details removed)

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

---

# Status at the time of writing (Dec 2, 2026)

- Stages 0 and 1 are complete. Chemical-distance figures in the table above are
  measured, not estimated.
- The reference implementation's source has been read, which is where the
  input-format problem in Amendment 1 came from.
- The measured reference data for the noise-ceiling test is still downloading.
  The analysis script is written and locked to Amendment 2, so the numbers will
  be scored against rules fixed before they arrived.
- No model inference has been run. Nothing in this design has been influenced by
  a model output.
- Total spend so far: zero.
