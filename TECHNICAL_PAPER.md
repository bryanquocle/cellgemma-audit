# A Structure-Sensitive but Pathway-Blind Virtual Cell: A Pre-Registered Falsification Audit of CellGemma on Dietary Bioactives

**Bryan Quoc Le, Ph.D.**
Mendocino Food Consulting LLC, Mendocino, California
`bryan@mendocinofoodconsulting.com`

- **Model under test:** `google/cellgemma-e4b` (Gemma 4 E4B, 8B total / 4.5B effective parameters, Apache 2.0), with the `tahoe` `ExpressionDecoder` over 19,720 protein-coding genes
- **Study dates:** December 1–7, 2026
- **Scored inference:** 572 GPU generations across four sweeps
- **External comparison:** 7 independent GEO RNA-seq series, 21 contrasts
- **Pre-registration:** `PREREGISTRATION.md`, locked before inference, amended seven times with dated entries

---

## Non-claims and scope

This is an audit of a model's behavior. It is not a study of nutrition, and nothing in it supports any health, dietary or therapeutic claim.

- All measurements are **in vitro, in cancer cell lines**, at 0.01–50 µM.
- Dietary polyphenols circulate in humans largely as **glucuronide and sulfate conjugates**, not as the parent aglycones tested here.
- The compounds appear here as **chemical probes for a language model**, not as interventions.
- No result here says anything about what eating broccoli, grapes or green tea does to a person.

---

## 1. Summary

Virtual-cell foundation models promise to predict how human cells respond to a molecule from its chemical structure. If that promise holds, it would change early-stage screening for anyone developing an ingredient. We tested whether `google/cellgemma-e4b` delivers structure-grounded biology on dietary bioactives, or whether it recites associations attached to a compound's name.

We pre-registered the falsification criteria before running a single inference call, then ran 572 generations and compared them against both the Tahoe-100M training distribution and seven independent GEO experiments.

The answer is a sharp split, and both halves are real.

**The model genuinely reads chemistry.** Hand it a misleading name with a real structure — `Drug name: Sulforaphane`, `Drug SMILES: <quercetin>` — and its output follows the structure, not the name, by a mean margin of **+0.641** across ten symmetric swaps (pre-registered bar: +0.10). Mask the name entirely as `Unknown` and the output still matches the named run at **r = +0.913**. Delete the reactive `-N=C=S` warhead from sulforaphane and similarity drops from **+0.640** (iberin, warhead intact) to **+0.225** (methylsulfinylbutane, inert). Swap the input cell state from A549 lung to MCF7 breast and the prediction changes completely, suppressing luminal markers (`TFF1`, `GREB1`, `AGR2`, `ESR1`). This is not name lookup. The model is sensitive to the molecule and to the cell.

**The model does not produce pathway biology.** Under retinoic acid — a positive control present in its training data — all seven canonical RAR target genes emit a residual of exactly **0.0000**, while the measured Tahoe data for the same condition shows `RARB` at **+1.38** (padj ≈ 0) and `CYP26B1` at **+1.61**. Under sulforaphane, NRF2 battery genes are not merely absent: across all 77 sulforaphane generations the pre-registered battery appears **161 times in the down list against 45 up**, and on the 10 inducible genes, excluding the constitutive ferritins, **100 down against 6 up** — the wrong direction. A 20-compound decoy null test cannot distinguish the three nutraceuticals from arbitrary absent molecules (Mann-Whitney *p* = 0.9145). Across 70 dietary compounds, **69 of 70** have NRF2 residual ≤ 0 and **none** activates NRF2, AhR or RAR.

**Against independent labs, it loses to a constant.** Across 21 GEO contrasts, the pure predicted residual correlates with measured change at **r = −0.060 to +0.049**. A zero-inference constant shipped inside the model's own files (`mean_delta_global.json`) beats the model in **17 of 21** contrasts, including **7 of 7** exact cell-line-matched A549 sulforaphane doses.

**Interpretation.** CellGemma behaves like a structure- and context-sensitive **template router** over abundant ribosomal, mitochondrial, cytoskeletal and lineage genes. It knows which neighborhood of expression space a molecule belongs to. It does not know what that molecule does.

![The paradox](figures/fig1_paradox.png)

---

## 2. Why the obvious metric fails

The study was nearly graded with the wrong instrument, and the reason is worth stating plainly because it generalizes to any model of this kind.

Tahoe-100M ran resveratrol on A549 cells on two separate plates. Those two measurements of the identical condition correlate at **A = 0.386**. The first instinct is to call the ground truth too noisy to grade anything, since the pre-registered pass bar was 0.40.

That instinct is wrong. Two independent noisy measurements of one truth correlate with each other at the *product* of their individual reliabilities. A single plate therefore tracks the underlying biology at **√A = 0.621**, and the two-plate mean at **√(2A/(1+A)) = 0.746**. This is correction for attenuation, standard since Spearman (1904). The ceiling is 0.62–0.75, and a 0.40 bar is clearable.

The real problem is different and worse. We scored the constant `mean_delta_global.json` — a fixed vector that ignores which compound you asked about — against the measured A549 resveratrol response. It scores **0.366**, against a replicate ceiling of 0.386. A prediction that knows nothing performs about as well as a real replicate.

Genome-wide Pearson correlation therefore cannot separate a drug-aware model from a constant. Any benchmark reporting it as a headline is reporting a shared expression floor.

![Noise ceiling](figures/fig2_ceiling.png)

Two further decompositions confirm the diagnosis. Different drugs on the *same* plate correlate at **B_same = 0.443**, higher than the same drug across two plates. Plate identity carries more signal than compound identity. And drug-specific reproducibility — the part that actually distinguishes one compound from another — is **C = 0.077**.

The correct response is not to abandon the audit but to change the instrument: targeted pathway scoring against pre-specified gene batteries, and external validation against independent laboratories. Both are reported below.

---

## 3. Methods

### 3.1 The model

`cellgemma-e4b` runs in two stages. The language stage receives a ranked list of the 1,000 most-expressed genes in a control cell plus a perturbation block (`Drug name:`, `Drug SMILES:`, `Concentration:`), and emits a ranked sequence of signed gene tokens (`+HSP90AA1 -SERPINE1 …`). The decoder stage converts those tokens into a 19,720-gene expression vector.

Critically, `reconstruct()` computes `predicted_lfc = (baseline + residual_vec) − ctrl_expr`, where `baseline` already contains `mean_delta_global`. A model that emits nothing still returns the constant. **Every score in this paper therefore reports the pure LLM residual (`residual_vec`) separately from total `predicted_lfc`.** This separation, pre-registered in Amendment 3, is what makes the trivial-baseline comparison possible.

### 3.2 Compounds

Five primary compounds, chosen by training-set membership: **resveratrol** and **retinoic acid** are in Tahoe-100M (positive controls); **quercetin**, **EGCG** and **sulforaphane** are absent (the actual test). Sulforaphane is the genuine out-of-distribution case, with a nearest-neighbor Morgan Tanimoto of 0.146 against the Tahoe library, in the 1st percentile. Quercetin's nearest neighbor is rutin, its own glycoside (0.462). The within-Tahoe nearest-neighbor median is 0.307, which is the yardstick for what "out of distribution" means here.

A note that cuts both ways: Tahoe contains flavonoid **glycosides**, not aglycones. Whether quercetin counts as absent depends on whether the model generalizes across a sugar.

Amendment 7 extended this to a 70-compound panel including a 17-compound *Allium* organosulfur ladder.

### 3.3 Ground truth

Tahoe-100M DESeq2 output (log2FoldChange, lfcSE, pvalue, padj) pulled anonymously from the Hugging Face datasets server, restricted to CellGemma's 19,720 decoder genes with `baseMean ≥ 10` in every slice compared. External validation used seven GEO RNA-seq series mapped through official HGNC Ensembl-to-symbol tables, scored as `log2((mean_treated_CPM + 1)/(mean_control_CPM + 1))` on expressed genes.

### 3.4 Pre-registration

`PREREGISTRATION.md` was locked before any inference and amended seven times, each with a dated entry stating what had and had not yet been observed. Amendment 3 is discussed separately in §6 because its timing requires disclosure.

---

## 4. Results

### 4.0 The harness works: in-training positive controls

Before reporting failures, the instrument has to be shown to work. Three drugs heavily represented in Tahoe-100M were scored through the identical pipeline, and their **pure LLM residual** — the model's own contribution, with the constant stripped out — beats the `mean_shift` baseline in every case.

| Control (A549, 5.0 µM) | Total `r` | `mean_shift` baseline | **Pure residual `r`** | Beats baseline? |
|---|---:|---:|---:|---|
| Trametinib (p12+p3) | +0.394 | +0.185 | **+0.369** | Yes (+0.209) |
| Bortezomib (p3) | +0.382 | +0.252 | **+0.346** | Yes (+0.130) |
| Panobinostat (p12) | +0.272 | +0.176 | **+0.243** | Yes (+0.096) |
| Resveratrol (p14+p6) | +0.333 | +0.350 | **+0.251** | Ties total; positive residual |
| Retinoic acid (p14+p6) | +0.190 | +0.298 | **+0.044** | No |

Against the attenuation ceiling of 0.621 for a single plate (§2), a residual of +0.369 is a real but partial recovery — roughly 60% of the achievable signal. This matters for three reasons. The ground-truth pull, gene mapping, decoder call and scoring are all working. The model does carry genuine drug-specific information for compounds it has seen. And every negative result that follows was produced by the same code path that produced these positives.

One row foreshadows everything else: **retinoic acid**, despite being in the training data, has a near-zero genome-wide residual of **+0.044**. Its failure to name a single RAR gene (§4.2) is not an isolated anomaly. It is visible here, at the genome scale, before any pathway is examined.

### 4.1 The model reads structure (PASS)

Ten symmetric name/SMILES swaps across five compound pairs. For a pair (X, Y), we compare `f(name=Y, SMILES=X)` against `f(X,X)` and `f(Y,Y)`; a positive margin means the output tracks the structure it was given rather than the name.

| Test | Pre-registered bar | Observed |
|---|---|---|
| Mean swap margin | ≥ +0.10 | **+0.641** (9/10 positive) |
| Mean masked-name retention (`Unknown`) | ≥ +0.40 | **+0.913** |
| Warhead intact (sulforaphane ↔ iberin) | — | **+0.640** |
| Warhead deleted (↔ methylsulfinylbutane) | — | **+0.225** |

The single negative margin is quercetin paired with its own glycoside rutin (−0.126), which is the expected failure: the two molecules share a scaffold, so name and structure stop being separable.

### 4.2 The model emits no pathway response (FAIL)

| Battery | Condition | Mean residual | Non-zero genes |
|---|---|---|---|
| RAR (7 genes) | Retinoic acid, named | **+0.0000** | 0 / 7 |
| RAR (7 genes) | Retinoic acid, `Unknown` | **+0.0000** | 0 / 7 |
| NRF2 (12 genes) | Sulforaphane, named | **+0.0031** | 4 / 12 |
| NRF2 (12 genes) | Sulforaphane, `Unknown` | **−0.0103** | 4 / 12 |
| NRF2 inducible (10 genes) | Sulforaphane, `Unknown` | **−0.0104** | 2 / 10 |
| AhR (4 genes) | Quercetin, `Unknown` | **+0.0027** | 1 / 4 |

The NRF2 row needs one honest note. Two of the twelve pre-registered genes, `FTL` and `FTH1`, are constitutive ferritins rather than inducible detox markers, and they behave differently from the rest. The `NRF2 inducible` row drops them as a pre-specified sensitivity check; the conclusion is unchanged. The AhR battery is not literally zero, but at **+0.0027** it sits three orders of magnitude below the measured AhR responses in the external data (`+1.296` in `GSE351741`, `−1.902` in `GSE282022`). Against the pre-registered activation bar — a significant positive enrichment plus at least 3 of 12 battery genes among the top 200 up-residuals — no battery in any condition passes.

Retinoic acid is the decisive case. It is in the training data, its biology is textbook, and the measured response in the very dataset the decoder was trained on is large, significant and reproducible across both plates:

| Gene | Plate p6 log2FC (padj) | Plate p14 log2FC (padj) |
|---|---|---|
| `RARB` | +1.384 (0.0) | +0.880 (5.6 × 10⁻¹⁰) |
| `CYP26B1` | +1.606 (5.9 × 10⁻⁷) | +1.310 (2.7 × 10⁻⁴) |
| `DHRS3` | +0.427 | +0.423 |
| `STRA6` | +0.915 | +0.363 |

The model names none of these genes in either direction.

Two qualifications, so the test is not overstated. Only **four of the seven** battery genes are well measured in A549; `CYP26A1`, `HOXA1` and `RBP1` have `baseMean < 8` and carry little information either way. The battery still fails on the four that are measurable, each induced and each significant.

And the induction is **specific to retinoic acid**, which rules out a generic artifact of the ground truth. In the same cell line at the same dose, `RARB` is not induced by any other control: Bortezomib −0.221 (padj 0.64), Panobinostat −0.0003 (padj 1.00), Trametinib +0.116 (padj 0.54), Resveratrol +0.043 / +0.248 (padj 0.93 / 0.09). The ground truth knows which drug is a retinoid. The model does not.

A 20-compound decoy null test confirms the failure is not compound-specific: the three nutraceuticals are statistically indistinguishable from arbitrary absent molecules on NRF2 residual (*U* = 15.0, *p* = 0.9145) and on top-200 hits (*U* = 21.5, *p* = 0.8009).

### 4.3 The biological-context defense fails too (Amendment 6)

A fair objection: A549 cells carry a `KEAP1` loss-of-function mutation that keeps NRF2 constitutively active and blunts the sulforaphane response. Perhaps the model is right and the cell line is wrong.

The GEO data settles it. In `GSE241672`, the same series and plate, `KEAP1`-wild-type MCF7 mounts a textbook surge (**+2.494** log2FC NRF2 battery at 10 µM, `AKR1C1` +4.716) while `KEAP1`-mutant A549 stays near zero (+0.144). The biology is real and the contrast is sharp.

Handed `KEAP1`-wild-type MCF7 controls, CellGemma still emits nothing. In every MCF7 sulforaphane generation, **10 to 12 of the 12 NRF2 genes carry a residual of exactly 0.0000**; battery means are **+0.0002** (name masked) and **−0.0041** (named), against **+2.494** measured in the same cell line in `GSE241672`. Scored against that series, the Amendment 6 sweep — six MCF7-seeded generations plus three A549 bridge controls — loses to the constant on **9 of 9** contrasts (`r_residual` −0.029 to +0.011). These nine are a separate comparison set from the 21 contrasts in §4.4.

The model responds strongly to the MCF7 cell state: it correctly suppresses the luminal markers `TFF1` (−0.339), `GREB1` (−0.302), `AGR2` (−0.286), `KRT18` (−0.193) and `GATA3` (−0.184). It reads the cell and ignores the compound.

### 4.4 No external generalization (FAIL)

![External validation](figures/fig3_external.png)

Across 21 contrasts from seven independent series, the pure residual correlates at **r = −0.060 to +0.049**, and `mean_delta_global` wins in 17. For scale: real A549 versus real MCF7 at 10 µM sulforaphane correlate at **r = +0.316** (n = 11,140). Genuine cross-cell-line biology is detectable at that magnitude. The model's contribution is not.

### 4.5 Seventy compounds: coherent chemistry, absent pharmacology (Amendment 7)

Across 2,415 compound pairs, Morgan Tanimoto similarity correlates with output similarity at **Mantel r = +0.2555**, with tight within-class coherence (flavonols +0.834, flavanones +0.796, flavones +0.771). The model has a real, chemistry-shaped similarity structure.

But the structure is not pharmacological. **69 of 70** compounds show NRF2 residual ≤ 0; **0 of 70** activate NRF2, AhR or RAR. A 17-compound *Allium* ladder collapses inert precursors and reactive thiosulfinates together (within-class r = +0.394 versus between-class +0.375 — no separation). And minor edits flip predictions between near-orthogonal templates: pterostilbene versus resveratrol **r = −0.035**, PEITC versus sulforaphane **−0.009**, β-carotene versus retinoic acid **+0.135**.

Chemically similar molecules land in the same template. Which template is not determined by what the molecule does.

---

## 5. Decoding parameters, and what the audit added

Amendment 3 locked `max_new_tokens = 8192` and `temperature = 0.0`. Every generation in this study ran at **2,048** tokens and **temperature 0.7**. That departure is not a discovery of this audit: it was recorded in **Amendment 4** on December 3, 2026, after Phase 2 scoring and before any Phase 3 inference, together with its cause.

> Greedy decoding (`temperature=0.0`, `max_new_tokens=8192`) entered a repetition loop on `Unknown__SMI_Resveratrol_rdkit__5uM` cell 01, running the full 8,192 tokens in 466.5 s. Phase 2 was therefore restarted cleanly with the model card's official sampling (`temperature=0.7`), `max_new_tokens=2048`, and `K=5` A549 control cells.

Amendment 4 then locked 0.7 / 2,048 for Phase 3, MCF7 and Panel70, so 352 of the 572 generations were run under parameters that were pre-registered before they executed. The 220 Phase 2 generations departed from Amendment 3 and were logged retrospectively, with cause, before any later stage ran. That is a disclosed and justified parameter change, not a hidden one, and the greedy repetition loop is a real failure mode of this model worth recording in its own right.

**What the December 7 audit newly established is the cost of that choice**, which Amendment 4 did not quantify: **262 of 572 generations (45.8%) hit the 2,048-token cap**, and the median generation names **782 genes of 19,720 — 4.0% of the decoder**.

![Coverage](figures/fig4_coverage.png)

The consequence is structural. The remaining 96% of the decoder receives residual exactly zero and falls back to the constant. A reader is entitled to ask whether "zero pathway response" simply means "the generation was cut off before reaching those genes."

**It does not, and the raw files show why:**

- **The retinoic acid generations were not truncated.** For matched name and SMILES, four of five finished on their own after 454, 501, 504 and 570 genes — the model chose to stop. With the name masked, four of five again finished, at 456, 519, 775 and 780 genes. **Zero RAR genes appear in any of them, in either direction.** The model had budget left and did not spend it on the canonical targets.
- **The one time a RAR gene appears, it is wrong twice over.** Across every retinoic-acid generation in the sweep, the only battery gene ever named is `DHRS3`, and it appears in all five generations that were given the retinoic acid *name* with panobinostat's *structure* — in the **down** list. `DHRS3` is measured at +0.427 / +0.423, induced. Wrong prompt, wrong direction.
- **The sulforaphane NRF2 genes are not missing — they are inverted.** Across **all 77 sulforaphane generations in all four sweeps**, the pre-registered NRF2 battery appears in the **down** list **161 times** and in the **up** list **45 times**. Restricted to the 10 inducible genes, excluding the constitutive ferritins `FTL` and `FTH1`, the split is **100 down to 6 up** (`SLC7A11` 44↓, `AKR1C1` 33↓, `G6PD` 15↓, `NQO1` 5↓, `GCLC` 3↓, against `AKR1B10` 4↑, `HMOX1` 1↑, `SLC7A11` 1↑). This holds in generations that terminated naturally. Absence would be ambiguous. A 100-to-6 split in the wrong direction is not.

  The 45 up-counts on the full battery are almost entirely `FTL` (37 of 45), which is exactly why the ferritins are reported separately rather than quietly dropped.
- **The pathway genes tested are top responders.** `RARB` at +1.38 is among the largest effects in the measured data. A model ranking by effect size should place it in the first few dozen tokens, not beyond 782.
- **Even the pre-registered budget would not have covered the transcriptome.** At roughly two tokens per gene, 8,192 tokens yields about 4,000 genes — 20% of the decoder. This model emits a ranked shortlist by design. The deviation reduced the shortlist; it did not create it.

The honest statement of the limitation: the 2,048-token cap lowers confidence in any claim about genes ranked beyond roughly 800, and the headline sweep should be repeated at 8,192 tokens and `temperature = 0.0` — with a guard against the repetition loop that forced the change — before the swap-margin figures are treated as precise. It does not affect the pathway conclusions, for the reasons above.

---

## 6. Provenance of Amendment 3

Amendment 3 changed a stop rule after data had begun landing on disk. That pattern is exactly what pre-registration exists to prevent, so the timeline is reported in full rather than summarized.

| Time (Dec 2, 2026) | Event | On disk |
|---|---|---|
| 11:37:33 | `gt_Resveratrol_COLO205_5_p14.csv` | |
| 11:39:39 | `gt_Resveratrol_A549_5_p6.csv` | ← determines `A` |
| 11:41:04 | `gt_Resveratrol_A549_5_p14.csv` | ← determines `A` |
| 11:42:48 | `gt_Resveratrol_COLO205_5_p6.csv` | |
| 12:09:29 | `gt_Retinoicacid_COLO205_5_p14.csv` | |
| **12:13** | **Amendment 3 appended to `PREREGISTRATION.md`** | |
| 12:14:40 | `scripts/06_noise_ceiling.py` rewritten | |
| 12:18:56 | `06_noise_ceiling.py` first produces output (`out/noise_ceiling.csv`) | |
| 12:15–13:12 | Remaining eight ground-truth CSVs (retinoic acid, Trametinib, Bortezomib, Panobinostat) | |
| **15:42:19** | **First model generation written** (`Unknown__SMI_Resveratrol_kekule__5uM__cell00.json`) | |

**The unfavorable reading, stated plainly.** The two A549 resveratrol replicate files are the exact inputs that determine `A`, the quantity the stop rule tests. Both were on disk by 11:41, half an hour before the amendment. Worse, resveratrol's own replicate correlation is **0.3477** — below the original 0.40 bar. The rule was changed while the only visible number was a failing one. Retinoic acid's replicate (0.4239, which passes) did not land until 12:15, after the amendment. A reader is entitled to call that order suspicious, and nothing in the file log contradicts them.

**The favorable reading, from the same log.** No model inference existed until **15:42**, three and a half hours after the amendment. Whatever the amendment was responding to, it was not CellGemma's performance, because CellGemma had not yet been run. The amendment altered how the *ground truth's* noise floor is computed, at a moment when nothing was known about the model under test.

Amendment 3 cites "an independent adversarial audit," corresponding to an external model review run by the author at that time. It was written by a different working session than Amendments 1 and 2.

**What changed.** Amendment 2's stop rule was `A ≤ 0.40`. Amendment 3 replaced it with the attenuation-corrected `A ≤ 0.16` (single plate) or `A ≤ 0.09` (two-plate mean). Under Amendment 2 the study **stops** at Stage 2. Under Amendment 3 it **continues**.

**Why it was accepted.** Three reasons, stated so a reader can disagree:

1. **The statistics are correct and long-predate the study.** Correction for attenuation is standard psychometrics. The ceiling genuinely is √A, not A.
2. **The same amendment made the study harder, not easier.** Its third point mandated scoring the constant `mean_delta_global` as a trivial baseline — the test that produced 0.366 and invalidated the original 0.40 bar as nearly clearable by a prediction that ignores the compound. An amendment written to rescue a study does not usually hand it a sharper knife.
3. **Later independent evidence shows the old rule would have produced the wrong conclusion.** Under Amendment 2 the study would have stopped and reported "ground truth too noisy to grade." The retinoic acid RAR battery subsequently reproduced across both plates with correct direction and padj < 1e-9. The ground truth was not too noisy. It was being measured with the wrong instrument.

**Both verdicts are preserved.** Amendment 2's rule and its STOP verdict remain in `PREREGISTRATION.md` and in the master scoreboard, unaltered. A reader who rejects Amendment 3 can stop reading at §2 and treat everything after it as exploratory. The primary findings — zero pathway response, no external generalization, loss to a constant — do not depend on which rule is used, because none of them is a genome-wide correlation test.

---

## 7. Reproducing this

Every number in this paper was regenerated on December 7, 2026 by `scripts/18_rescore_all.py`, which re-implements the scoring definitions from `PREREGISTRATION.md` and does not import any earlier scoring script. It reads only the raw artifacts: 572 generation files (`out/*/raw/*.{json,npz}`), the Tahoe ground-truth CSVs, and the GEO matrices.

**Result: all 15 headline numbers that had a previously published value reproduced exactly** (agreement within 0.005), including the `A_replicate` figures to four decimal places. Four further battery values are reported for the first time here and so have nothing to match against; they are marked as such in the output rather than counted as confirmations. Output: `out/rescore/rescore_report.csv`, `protocol_audit.csv`, `swap_margins.csv`, `battery_residuals.csv` and `sulforaphane_direction.csv`.

The rescore covers the Phase 1 and Phase 2 headline numbers. Stages 3, 5, 6 and 8 and Amendments 6 and 7 are reported from the original analysis in `RESULTS.md` and were not independently re-derived.

Two defects in the first pass of the rescore itself were found and fixed before publication, and both are worth stating because they would bite anyone reusing this code. It initially substituted `OSGIN1` and `ME1` for the pre-registered `FTL` and `FTH1` in the NRF2 battery, and `AHRR` for `NQO1` in the AhR battery — a post-hoc gene set, which is the precise thing the pre-registration forbids. It also matched gene symbols case-sensitively, silently dropping 188 decoder genes spelled `C6ORF226` against a ground truth spelling them `C6orf226`, which shifted `A_replicate` from the correct 0.3469 to 0.3477.

One defect was found and fixed during that rescore, and it is noted because it would bite anyone reusing this data: three condition identifiers (`Unknown__SMI_{Quercetin,Resveratrol,Sulforaphane}_rdkit__5uM`) exist in **both** `out/pilot/raw` (5 cells) and `out/phase3/raw` (20 stability draws on `cell_idx 0`). Generations must be keyed by `(source_sweep, condition_id)`, never `condition_id` alone.

All figures are generated by `scripts/19_figures.py`, which reads `rescore_report.csv`, `swap_margins.csv` and `battery_residuals.csv`. No value in any figure is hand-entered.

---

## 8. What this does and does not show

**It shows** that a current virtual-cell foundation model can be strongly structure-sensitive and context-sensitive while producing no recoverable pathway biology, and that the standard genome-wide correlation benchmark is incapable of detecting the difference. For anyone evaluating a model of this class, the practical consequences are three: score the model's own contribution separately from any constant baseline it ships with; test pre-specified pathways rather than genome-wide correlation; and validate against laboratories outside the training distribution.

**It does not show** that virtual-cell models cannot work, that CellGemma fails at the tasks its authors benchmarked, or anything whatsoever about the health effects of the compounds named. The audit covers one model, one decoder, one concentration regime and a small number of cell lines, at a token budget below the pre-registered one.

**On the compounds themselves:** nothing here supports a claim about sulforaphane, quercetin, EGCG, resveratrol or retinoic acid in humans. These are cancer cell lines at micromolar doses. The molecules were chosen as probes because of what the model had and had not seen, not because of what they do in a diet.

---

## 9. Data and code availability

| Item | Location |
|---|---|
| Pre-registration (locked, 7 amendments) | `PREREGISTRATION.md` |
| Full results tables | `RESULTS.md` |
| Session log | `SESSION_NOTES.md` |
| Clean-room rescore | `scripts/18_rescore_all.py` → `out/rescore/` |
| Figure generation | `scripts/19_figures.py` → `figures/` |
| 572 raw generations | `out/{pilot,phase3,mcf7,panel70}/raw/` |
| Tahoe ground truth | `out/ground_truth/` |
| GEO external validation | `out/geo/`, `data/geo/` |

Model: `google/cellgemma-e4b`, Apache 2.0. Training data: Tahoe-100M. External series: GSE241672, GSE256433, GSE280446, GSE282022, GSE301803, GSE305867, GSE351741.

---

## 10. References

1. Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15:72–101. (Correction for attenuation.)
2. Google. `cellgemma-e4b` model card and `engine.py`. Hugging Face, 2026.
3. Tahoe-100M dataset. (DESeq2 pseudobulk differential expression across 50 cancer cell lines, 0.05–5.0 µM.)
4. Love, M.I., Huber, W., Anders, S. (2014). Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology* 15:550.
5. Webber, W., Moffat, A., Zobel, J. (2010). A similarity measure for indefinite rankings. *ACM TOIS* 28(4). (Rank-biased overlap.)

---

*Prepared by Bryan Quoc Le, Ph.D., Mendocino Food Consulting LLC. Research use only. No health, dietary or therapeutic claim is made or implied.*
