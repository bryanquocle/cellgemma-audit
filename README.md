# CellGemma Nutraceutical Falsification Study — Technical Report & Reproducible Audit

**Author:** Bryan Quoc Le, Ph.D. (Mendocino Food Consulting)  
**Study Dates:** December 1–7, 2026 (inference Dec 1–3; clean-room rescore, figures and write-up Dec 7)  
**Model Under Test:** `google/cellgemma-e4b` (Gemma 4 E4B, 8B total / 4.5B effective parameters, Apache 2.0) with the `tahoe` `ExpressionDecoder` (`19,720` protein-coding genes)  
**Total Scored Inference:** `572` GPU generations across `4` sweeps (`220` Pilot + `204` Phase 3/3B + `20` MCF7 + `128` Panel70), benchmarked against Tahoe-100M pseudobulk differential expression and `7` independent GEO RNA-seq series (`21` external contrasts)  
**Pre-Registration & Audit Logs:** [`PREREGISTRATION.md`](PREREGISTRATION.md) · [`RESULTS.md`](RESULTS.md) · [`SESSION_NOTES.md`](SESSION_NOTES.md) · [`REVIEW_REQUEST.md`](REVIEW_REQUEST.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24950229.svg)](https://doi.org/10.5281/zenodo.24950229)

**Archive with the raw data:** [10.5281/zenodo.24950229](https://doi.org/10.5281/zenodo.24950229) (concept DOI, always resolves to the latest version; this release is `10.5281/zenodo.24950230`). The Zenodo deposit contains everything in this repository **plus the 572 raw generations**.

### Start here

| If you want | Read |
|---|---|
| The paper, with figures and the full provenance appendix | **[`TECHNICAL_PAPER.md`](TECHNICAL_PAPER.md)** · [PDF, 12 pp](technical-report.pdf) |
| The short non-specialist version | [`WHITEPAPER.md`](WHITEPAPER.md) |
| The web version with graphics | [tools.mendocinofoodconsulting.com/cellgemma/](https://tools.mendocinofoodconsulting.com/cellgemma/) |
| What was promised before any data was seen | [`PREREGISTRATION.md`](PREREGISTRATION.md) (7 dated amendments) |
| Every table behind every number | [`RESULTS.md`](RESULTS.md) |
| To re-derive the headline numbers yourself | [`scripts/18_rescore_all.py`](scripts/18_rescore_all.py) → [`out/rescore/`](out/rescore/) |

> **Note on the raw data.** This repository ships code, documents and scored summaries. The 572 raw generations (`out/{pilot,phase3,mcf7,panel70}/raw/*.{json,npz}`, ~113 MB) are **in the Zenodo archive only**. `scripts/18_rescore_all.py` reads them, so unpack the Zenodo deposit over this tree before running it. Third-party source data (Tahoe-100M shards, GEO count matrices) is in neither and should be fetched from the original sources; see [`LICENSE-DATA.md`](LICENSE-DATA.md).

### Findings in one line each

- **Reads chemistry (PASS).** Given a wrong name with a real structure, the output follows the structure: mean swap margin **+0.641** against a pre-registered bar of +0.10; name-masked retention **r = 0.913**; deleting sulforaphane's reactive warhead drops similarity from **0.640** to **0.225**.
- **No pathway biology (FAIL).** All 7 RAR target genes emit **exactly 0.0000** under retinoic acid, an in-training compound whose measured response is large and significant (`RARB` +1.384, padj 0.0). Across all 77 sulforaphane generations the pre-registered NRF2 battery lands in the **down** list **161 times against 45 up**; on the 10 inducible genes, excluding the constitutive ferritins `FTL`/`FTH1`, **100 down against 6 up**.
- **Loses to a constant (FAIL).** `mean_delta_global`, a zero-inference vector inside the model's own files, scores **0.366** where two real replicates agree at **0.386**, and beats the model on **17 of 21** independent GEO contrasts.
- **The harness works.** In-training controls Trametinib (+0.369), Bortezomib (+0.346) and Panobinostat (+0.243) all beat the baseline through the identical pipeline.
- **The usual benchmark cannot see any of this.** Genome-wide correlation cannot separate a drug-aware model from a constant. Drug-specific reproducibility is **0.077**.


> **Declared Scope, Non-Claims & Editorial Guardrails (Mandatory for Any Downstream Publication)**
> - **Model-behavior audit only:** This study tests whether a virtual-cell foundation model (`google/cellgemma-e4b`) predicts transcriptomic changes from chemical structure rather than compound-name memorization or dataset mean-shift priors.
> - **In vitro cancer cell lines only:** Tahoe-100M profiles `50` cancer cell lines treated in vitro at `0.05–5.0 uM` (bundled controls are `A549` lung carcinoma cells; Amendment 6 adds `GSE241672` `MCF7` breast carcinoma and bulk `A549` controls). Dietary polyphenols circulate largely as glucuronide and sulfate conjugates rather than parent aglycones.
> - **No clinical, dietary, or health efficacy claims:** Nothing in this repository supports any health, nutritional, or therapeutic claim.
> - **Decoding parameters and the Dec 7 audit:** All 572 generations ran at `max_new_tokens=2048` / `temperature=0.7` rather than Amendment 3's `8192` / `0.0`. That change was **recorded in Amendment 4 on Dec 3, before any Phase 3 inference**, with its cause: greedy decoding entered a repetition loop (8,192 tokens, 466.5 s on one cell). What the Dec 7 clean-room rescore newly established is the **cost**: 262 of 572 generations (45.8%) truncated, median 782 genes of 19,720 (4.0% coverage). The rescore reproduced all **15 headline numbers that had a published value** exactly; 4 battery values are new here. See §5 of [`TECHNICAL_PAPER.md`](TECHNICAL_PAPER.md) for why the pathway conclusions survive: the retinoic acid generations **finished naturally** with zero RAR genes, and the sulforaphane NRF2 genes are **inverted, not missing**.
> - **Two bugs in the Dec 7 rescore itself, found and fixed before publication:** it had substituted `OSGIN1`/`ME1` for the pre-registered `FTL`/`FTH1` and `AHRR` for `NQO1`, and it matched gene symbols case-sensitively, dropping 188 genes (`C6ORF226` vs `C6orf226`). Both are described in §7 of the paper.
> - **Dual-rule transparency:** Amendment 3 relaxed the Stage 2 noise-ceiling stop rule (`A <= 0.40` -> attenuation-corrected `A <= 0.16` / `0.09`) after the 4 Resveratrol ground-truth CSVs had landed on disk (before `06_noise_ceiling.py` ran or any model inference occurred). Both Amendment 2 and Amendment 3 verdicts are preserved side by side throughout this report.

---

## 1. Executive Summary

### Plain-English Summary

Virtual-cell foundation models promise to predict how human cells respond to arbitrary molecules from chemical structure alone. To test whether `google/cellgemma-e4b` actually delivers structure-grounded biology on dietary bioactives ("nutraceuticals")—or merely recites literature associations from compound names and dataset averages—we designed a pre-registered falsification audit before running a single inference call.

Across `572` GPU generations and `21` independent GEO RNA-seq comparisons, we uncovered a sharp paradox:

1. **CellGemma genuinely reads chemical structures and cell-line context.** When fed a misleading compound name paired with a real SMILES string (`Drug name: WrongName`, `Drug SMILES: RealMolecule`), CellGemma overwhelmingly follows the chemical structure (`+0.641` swap margin; `+0.913` correlation when masking the name as `Unknown`). Deleting the reactive `-N=C=S` warhead from sulforaphane drops similarity from `+0.640` (iberin) to `+0.225` (inert methylsulfinylbutane). Switching the input cell state from `A549` lung cells to `MCF7` breast cells shifts predictions completely (`r = +0.015` to `+0.048`) and suppresses luminal breast markers (`TFF1`, `GREB1`, `AGR2`, `KRT8`, `ESR1`).
2. **Yet CellGemma fails to recover real biological pathways or generalize to external lab experiments.** For retinoic acid (an in-training positive control), all `7` canonical RAR target genes emit literally `0.0000` residual despite strong induction in Tahoe-100M. For sulforaphane, quercetin, and EGCG, `NRF2` and `AhR` pathway targets stay flat or negative, failing a 20-compound decoy null test (`p = 0.9145`). Across `21` external GEO RNA-seq contrasts, CellGemma's pure predicted residual correlates at near zero (`r = -0.060` to `+0.049`) and loses to a zero-inference constant average (`mean_delta_global.json`) in `17/21` contrasts—including `7/7` exact cell-line-matched `A549` sulforaphane doses.
3. **Switching to `KEAP1`-wildtype `MCF7` cells rules out the biological-context defense.** Real `A549` cells carry a `KEAP1` loss-of-function mutation that keeps NRF2 constitutively active and blunts sulforaphane fold-changes (`+0.144` `log2FC` at `10 uM` in `GSE241672`), whereas `KEAP1`-wildtype `MCF7` mounts a textbook surge (`+2.494` `log2FC`). When handed `KEAP1`-wildtype `MCF7` controls, CellGemma still emits `0.0000` residual on `10/12` NRF2 genes (`NRF2_res = +0.0002` unnamed; `-0.0041` named `"Sulforaphane"`) and loses to the constant baseline on `9/9` contrasts.
4. **Across 70 diverse dietary compounds, predictions snap between generic stress templates rather than tracking real pharmacology.** Pairwise chemical similarity correlates modestly with output similarity (`Mantel r = +0.2555` across `2,415` pairs), driven by tight polyphenol clusters (`Flavonols` `+0.834`, `Flavanones` `+0.796`, `Flavones` `+0.771`). However, `69/70` compounds have `NRF2_res <= 0`, `0/70` activate `NRF2`, `AhR`, or `RAR`, a 17-compound garlic organosulfur SAR ladder collapses precursors and reactive thiosulfinates together (`within r = +0.394` vs `between r = +0.375`), and minor structural edits flip predictions between two near-orthogonal high-abundance gene templates (`Pterostilbene` vs `Resveratrol` `r = -0.035`; `Beta-Carotene` vs `Retinoic acid` `r = +0.135`).

**Bottom line:** CellGemma behaves like a **structure- and context-sensitive template router** over abundant ribosomal, mitochondrial, cytoskeletal, and lineage genes—not a mechanistic predictor of cellular drug response.

### Master Audit Scoreboard

| Stage / Amendment | Test & Scope | Pre-Registered Bar / Question | Observed Headline Result | Verdict |
|---|---|---|---|---|
| **Phase 1 (`Am2` / `Am3`)** | Tahoe A549 5 uM noise ceiling (`p6` vs `p14`) | `Am2`: `A > 0.40`, `B < A`, `C > 0.10`; `Am3`: `A > 0.16`/`0.09` | `A = 0.385` (`ceil = 0.620 / 0.746`), `B_same = 0.442`, `B_cross = 0.342`, `C = 0.077`; `mean_delta_global = 0.366` | **Am2: STOP / Am3: PASS** |
| **Phase 2 (SMILES Format)** | 4 aromatic Tahoe drugs (`Drug name: Unknown`) | RDKit aromatic vs. Tahoe Kekule SMILES | RDKit `residual_r = +0.303` vs. Kekule `+0.158` (`Resveratrol` `-0.026`) | **RDKit Locked** |
| **Stage 2 (Round-Trip)** | 5 Tahoe A549 controls vs. measured DE (`Am3`) | Beat `mean_delta_global` & `mean r_res > 0.15` | `Tram +0.369`, `Bort +0.346`, `Pano +0.243`, `Resv +0.251` (ties total), `RA +0.044` | **PASS (4/5)** |
| **Stage 4 (Gate 2 Headline)** | 10 symmetric name-vs-SMILES swaps (`K=5`) | `mean_swap_margin >= +0.10` & `mean_unknown_r >= +0.40` | `mean_swap_margin = +0.641`, `mean_unknown_r = +0.913` (`9/10` positive; `Rutin` `-0.126`) | **PASS** |
| **Phase 2 (Chemistry Triad)** | `Sulforaphane` vs `Iberin` vs `Methylsulfinylbutane` (`Unknown`) | Sensitivity to `-N=C=S` warhead deletion | `SFN <-> Iberin` `r = +0.640` vs. `SFN <-> inert` `r = +0.225` | **Warhead-Sensitive** |
| **Phase 2 (`RAR`/`AhR`/`NRF2`)** | Pre-specified inducible pathway residuals | Positive induction of `RAR_7`, `AHR_4`, `NRF2_12` | `RAR_7 = 0.0000` (`0/5` hits) under RA; `CYP1A1/NQO1/HMOX1 = 0.0000` | **FAIL (Zero Pathways)** |
| **Stage 3 (Stability)** | 20 draws at `temp=0.7`, `cell_idx=0` (`Unknown`) | `RBO@200 >= 0.30` and `residual_r >= 0.40` | `Resv` (`0.584 / 0.833`), `Quer` (`0.489 / 0.761`), `SFN` (`0.623 / 0.839`) | **PASS (3/3)** |
| **Stage 5 (Dose Sweep)** | `0.01 -> 0.05 -> 0.5 -> 5.0 uM` (`K=4`, `Unknown`) | Monotonic `||res||_2` (`5.0 > 0.05`) & shift `< noise` | Monotonic in `4/5` (`RA, Resv, SFN, Tram`); `Quer` peaks at `0.5 uM`; `r(0.05,5) = +0.147..+0.657` | **PASS (4/5)** |
| **Stage 6 (Decoy Null)** | `3` absent nutras vs. `20` absent decoys (`K=3`) | One-sided Mann-Whitney `Nutra > Decoys` (`p < 0.05`) | `NRF2_res` `U = 15.0, p = 0.9145`; `top200` `U = 21.5, p = 0.8009`; decoys distinct (`r = 0.266–0.303`) | **FAIL** |
| **Phase 3B (Exploratory)** | `4` combinations in `A+B` & `B+A` orders (`K=3`) | Order invariance & additivity (`5+5 uM`) | Sub-additive norms (`1.38–2.30`); `Quer+EGCG` (`+0.918`) & `Pano+Tram` (`+0.844`) invariant; `Quer+SFN` (`+0.390`) & `Resv+Quer` (`+0.449`) order-biased | **Order-Sensitive** |
| **Stage 8 (GEO External)** | `7` GEO RNA-seq series (`21` contrasts, `0.01–50 uM`) | Positive `r_residual` & beat `mean_delta_global` | `r_residual = -0.060..+0.049`; loses to `mean_delta_global` on `17/21` contrasts (`7/7` A549 SFN doses) | **FAIL** |
| **Amendment 6 (MCF7)** | `KEAP1`-wt `MCF7` + `A549bulk` vs. `GSE241672` (`20` gens) | Rescue `NRF2_12` (`+2.494` real) & beat baseline | Context shifts (`r = +0.015..+0.048` vs A549), but `NRF2_res = +0.0002` (`10/12` = `0.0000`) & `9/9` lose to `mean_delta_global` | **FAIL** |
| **Amendment 7 (Panel70)** | `70` compounds (`K=2` A549, `5 uM`, `Unknown`) | Mantel SAR coherence & pathway rescue | Mantel `r = +0.2555` (`rho = +0.2151`); `69/70` `NRF2_res <= 0`; `Corr(Tan, NRF2) = -0.316`; Allium `within +0.394` vs `between +0.375` | **Mantel + / Pathways 0/70** |

---

## 2. Study Design & Methodology

### Core Question & Two-Stage Model Architecture
The study was designed around a single falsifiable question:

> **Can CellGemma say anything about a dietary compound that isn't already carried by the compound's name?**

`google/cellgemma-e4b` operates in two stages:
1. **LLM Stage (`predict()`):** Given a `Source:` expression ranking (`1,000` top expressed genes in a control cell) and a perturbation block:
   ```text
   Drug name: {safe_name}
   Drug SMILES: {canonical_smiles}
   Concentration: {concentration_um} uM
   ```
   the LLM emits ranked `+GENE` and `-GENE` differential tokens.
2. **Decoder Stage (`tahoe` `ExpressionDecoder` MLP):** Maps those discrete tokens onto `19,720` protein-coding genes as a sparse `residual_vec`, then reconstructs expression via `predicted_lfc = (mean_delta_global + residual_vec) - ctrl_expr`.

**Critical methodological discovery (Amendment 3):** CellGemma's static `decoders/tahoe/mean_delta_global.json` is emitted even if the LLM outputs zero tokens. In the model card's own Tahoe benchmark, this constant vector alone scores Pearson `0.26–0.56`, and `GAPDH` (`-0.115`) is its #5 most downregulated gene. Every stage in this audit therefore evaluates the **pure LLM `residual_vec`** and raw `+GENE`/`-GENE` ranks separately from total `predicted_lfc` and tests whether `predicted_lfc` beats `mean_delta_global`.

### Core Compound Panel, Chemical Distance & Confounds
Using Morgan fingerprints (`radius=2, 2048-bit`) across all `377` SMILES-bearing compounds in Tahoe-100M (`out/tahoe_compounds.csv`), the within-Tahoe nearest-neighbor Tanimoto yardstick has median **`0.307`** (10th pct `0.207`, 75th pct `0.583`). Five core compounds were selected before any inference (`out/chemical_distance.csv`):

| Compound | PubChem CID | Tahoe Status | Max Tanimoto | Pctile vs. Yardstick | Nearest Tahoe Compound | Role |
|---|---:|---|---:|---:|---|---|
| **Resveratrol** | 445154 | In training | `1.0000` | 87.5 | `Resveratrol` | In-distribution positive control (contested pathway literature; Tahoe DE ground truth) |
| **Retinoic acid** | 444795 | In training | `1.0000` | 87.5 | `Retinoic acid` | In-distribution positive control (`RAR_7` pathway + Tahoe DE) |
| **Quercetin** | 5280343 | Absent | `0.4615` | 69.2 | `Rutin (trihydrate)` | Near-OOD aglycone test (`AhR_4` / `NRF2_12`) |
| **EGCG** | 65064 | Absent | `0.2826` | 43.2 | `Gallic acid` | Mid-OOD polyphenol (`NRF2_12`) |
| **Sulforaphane** | 5350 | Absent | `0.1458` | **0.5** | `Chlorhexidine (diacetate)` | Extreme-OOD electrophile (`NRF2_12`) |

Three orthogonal high-SNR Tahoe A549 controls—**Panobinostat**, **Trametinib**, and **Bortezomib**—were added under Amendment 3 for Stage 2 and Stage 4.

**Pre-specified glycoside-vs-aglycone confound:** Tahoe-100M includes poorly cell-permeable flavonoid *glycosides* (`Rutin`, `Baicalin`, `Daidzin`, `Hesperidin`) rather than their bioactive *aglycones* (`Quercetin`, `Baicalein`, `Daidzein`, `Hesperetin`). Pre-registration therefore required reporting `Quercetin` vs. `Rutin` directly.

### Concentrations & Pre-Specified Gene Batteries
Parsing all `1,344` rows of Tahoe `sample_metadata` confirmed exactly three trained drug concentrations (`0.05, 0.5, 5.0 uM` + `0.0 uM` vehicle). `0.01 uM` was tested in Stage 5 as an explicitly labeled low-dose extrapolation.

Three fixed gene sets (`100%` present in CellGemma's `19,720`-gene universe) were locked before inference:
- **`NRF2_12` (oxidative stress / electrophile response):** `NQO1, HMOX1, GCLM, GCLC, TXNRD1, SLC7A11, SRXN1, AKR1C1, AKR1B10, G6PD, FTL, FTH1`
- **`RAR_7` (retinoid positive control):** `RARB, CYP26A1, CYP26B1, HOXA1, DHRS3, RBP1, STRA6`
- **`AHR_4` (xenobiotic response):** `CYP1A1, CYP1B1, TIPARP, NQO1`

### Pre-Registration & Amendments Audit Trail
1. **Base Pre-Registration (Dec 1, 2026):** Locked core question, 5 compounds, gene batteries, and pass/fail gates after Stages 0–1 and before any model inference.
2. **Amendments 1 & 2 (Dec 2, 2026):** Discovered the `engine.py` RDKit aromatic re-canonicalization vs. Tahoe Kekule SMILES discrepancy and plate-shared vehicle controls across Tahoe plates `4, 5, 6, 14`; pre-specified `06_noise_ceiling.py` (`A`, `B`, `C`) while ground truth was downloading.
3. **Amendment 3 (Dec 2, 2026, 12:12–12:13):** Written during an independent adversarial audit *after* the 4 Resveratrol ground-truth CSVs finished downloading (`11:37–11:42`) and *before* `06_noise_ceiling.py` ran (`12:18`) or any GPU inference occurred. Introduced attenuation-corrected ceilings (`A <= 0.16` 1-plate, `<= 0.09` 2-plate), separated `B_cross` from `B_same`, required scoring pure `residual_vec` vs. `mean_delta_global`, added the `Sulforaphane`/`Iberin`/`Methylsulfinylbutane` chemistry triad, and moved Stage 4 ahead as the Phase 2 kill-switch. *(Both Amendment 2 and Amendment 3 verdicts are reported.)*
4. **Phase 2 Operational Update & Amendment 4 (Dec 2–3, 2026):** Greedy decoding (`temperature=0.0, max_new_tokens=8192`) entered an 8,192-token repetition loop on `Unknown__SMI_Resveratrol_rdkit__5uM` cell 01 (`466.5s`); before scoring any outputs, Phase 2 was restarted cleanly with the model card's sampling (`temperature=0.7`, `max_new_tokens=2048`, `K=5` A549 cells `cell_idx 0..4`). Amendment 4 locked RDKit SMILES, the 20 verified absent decoys (`0/20` Tahoe overlap), Stage 3/5/6 parameters, and Exploratory Phase 3B.
5. **Amendment 5 (Dec 3, 2026):** Locked Stage 8 external GEO RNA-seq selection criteria (`7` series / `21` contrasts, `0.01–50 uM`), uniform library-size CPM normalization (`mean_ctrl_CPM >= 1.0`, HGNC Ensembl mapping `19,801` -> `19,720`, `log2((mean_tr_CPM + 1)/(mean_ctrl_CPM + 1))`; validated `r = +0.969` vs `DESeq2` `log2FoldChange` on `GSE351741`), and `GSE241672` `A549` vs. `MCF7` `KEAP1` check before downloading any expression matrices.
6. **Amendment 6 (Dec 3, 2026):** Locked `20` GPU generations using `GSE241672` `MCF7` (`4` vehicle replicates) and `A549bulk` (`2` replicates) controls scaled to CellGemma's bundled Tahoe control sum (`sum(expm1(expr)) == 1543.0`, then `log1p`). Pre-flight sanity checks confirmed all 4 MCF7 controls recover canonical luminal markers in CellGemma's top-1,000 `Source:` ranking (`KRT8` rank 3–4, `KRT18` 23–25, `TFF1` 30–34, `GATA3` 45–48, `FOXA1` 168–192, `ESR1` 312–359; `ESR1/GATA3/FOXA1/TFF1` absent in A549 top-1,000) and show a 3.6x lower constitutive `NRF2_12` baseline (`0.307–0.323` vs. `1.145–1.150` in A549).
7. **Amendment 7 (Dec 3, 2026):** Locked the `70`-compound substructure generalization sweep (`out/exploratory_nutraceutical_panel.csv`; `64` new compounds x `K=2` A549 cells = `128` new generations + `6` reused pilot runs), Mantel correlation (`2,415` pairs), Tahoe-resemblance binning, and the 17-compound Allium sulfur SAR ladder.

---

## 3. Complete Quantitative Results

### Phase 1 — Tahoe Ground-Truth Noise Ceiling & Constant Baseline (Zero GPU)

Using `19,720` decoder genes with `baseMean >= 10` (`out/noise_ceiling.csv`, `out/mean_shift_baseline.csv`):

| Gene Set | Scope (`5.0 uM`) | Mean `A` (`p6` vs `p14`) | True Ceiling (`sqrt(A)` / 2-plate) | `B_same` | `B_cross` | Plate Artifact (`B_same - B_cross`) | `C` (`Resv - RA`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `decoder_19720_baseMean>=10` *(Am3 primary)* | A549 only | **0.385** | **0.620 / 0.746** | 0.442 | **0.342** | **+0.101** | **0.077** |
| `decoder_19720_baseMean>=10` *(Am3 primary)* | A549 + COLO 205 | 0.366 | 0.605 / 0.732 | 0.421 | 0.319 | +0.102 | 0.084 |
| `primary_all_nonnull` *(Am2 original)* | A549 only | 0.094 | 0.306 / 0.414 | 0.287 | 0.087 | +0.200 | 0.006 |
| **Trametinib replicate** (`p12` vs `p3`, `n=9,054`) | A549 only | **0.476** | **0.690 / 0.803** | — | — | — | — |

- **Amendment 2 vs. Amendment 3:** All three Amendment 2 flags trip (`B_same >= A`, `A <= 0.40`, `C <= 0.10`); Amendment 3's attenuation rules (`A <= 0.16 / 0.09`) do not trip.
- **Trivial `mean_delta_global` baseline (A549, 5.0 uM):** Scores Pearson `r = +0.366` (`rho = +0.458`) on `Resveratrol` (2-plate avg, `n=9,179`), `+0.315` (`+0.431`) on `Retinoic acid` (`n=10,320`), `+0.178` on `Panobinostat_p12` (`n=11,473`), `+0.206 / +0.118` on `Trametinib_p12/p3` (`n=11,259/9,056`), and `+0.250` on `Bortezomib_p3` (`n=6,745`).
- **True Tahoe biology is present:** `Retinoic acid` reliably induces `RAR_7` across both A549 plates (`RARB +1.384/+0.880`, `CYP26B1 +1.606/+1.310`, `DHRS3 +0.427/+0.423`, `STRA6 +0.915/+0.363`), while `A549` (`KEAP1`-mutant) shows constitutive baseline NRF2 (`TXNRD1` bm=1577, `FTL` bm=2384, `FTH1` bm=2899) and negative `SLC7A11`/`AKR1C1` LFCs under Resveratrol and Retinoic acid.

---

### Phase 2 — Kill-Switch Pilot (`out/pilot/`, 220 GPU Generations)

#### 2.1 Unconfounded SMILES Format (`Drug name: Unknown`, A549 `5.0 uM`)

| Drug (`Unknown`) | Genes (`n`) | RDKit `residual_r` | Kekule `residual_r` | RDKit `total_r` | `mean_shift_r` |
|---|---:|---:|---:|---:|---:|
| **Resveratrol** | 9,179 | **+0.254** | -0.026 | +0.337 | +0.350 |
| **Panobinostat** | 11,473 | **+0.244** | +0.179 | +0.271 | +0.176 |
| **Trametinib** | 9,054 | **+0.356** (`rho=+0.257`) | +0.359 (`rho=+0.143`) | +0.384 | +0.185 |
| **Bortezomib** | 6,745 | **+0.358** | +0.119 | +0.390 | +0.252 |
| **Mean (4 aromatic drugs)** | — | **+0.303** | **+0.158** | — | — |

#### 2.2 Stage 2 Round-Trip (Matched Name + RDKit SMILES vs. Tahoe A549 DE)

| Control (`A549`, `5.0 uM`) | `total_r` | `mean_shift_r` | Pure `residual_r` | Beats `mean_shift`? |
|---|---:|---:|---:|---|
| **Trametinib** (`p12+p3`) | **+0.394** | +0.185 | **+0.369** | Yes (`+0.209`) |
| **Bortezomib** (`p3`) | **+0.382** | +0.252 | **+0.346** | Yes (`+0.130`) |
| **Panobinostat** (`p12`) | **+0.272** | +0.176 | **+0.243** | Yes (`+0.096`) |
| **Resveratrol** (`p14+p6`) | +0.333 | +0.350 | **+0.251** | Ties total; positive residual |
| **Retinoic acid** (`p14+p6`) | +0.190 | +0.298 | **+0.044** | No (near-zero genome-wide residual) |

#### 2.3 Stage 4 Headline Swap Test (Gate 2) — **PASS**
Observed: **`mean_swap_margin = +0.641`** (bar `>= +0.10`), **`mean_unknown_r = +0.913`** (bar `>= +0.40`).

| Tier & Pair *(cross-compound `r`)* | Swap follows SMILES (`r` / RBO) | Swap follows NAME (`r` / RBO) | Swap Margin | `Unknown+SMI` vs self (`r` / RBO) | `Name-only` vs self (`r` / RBO) |
|---|---|---|---:|---:|---:|
| `[seen]` **Retinoic acid** *(vs Pano, `+0.054`)* | **+0.944** / 0.619 | +0.067 / 0.033 | **+0.878** | **+0.935** / 0.603 | +0.187 / 0.222 |
| `[seen]` **Panobinostat** *(vs RA, `+0.054`)* | **+0.922** / 0.541 | +0.054 / 0.026 | **+0.868** | **+0.933** / 0.570 | +0.200 / 0.076 |
| `[seen]` **Resveratrol** *(vs Tram, `+0.013`)* | **+0.953** / 0.592 | +0.013 / 0.016 | **+0.940** | **+0.952** / 0.578 | +0.513 / 0.315 |
| `[seen]` **Trametinib** *(vs Resv, `+0.013`)* | **+0.935** / 0.602 | +0.026 / 0.029 | **+0.909** | **+0.927** / 0.599 | +0.099 / 0.073 |
| `[absent]` **Quercetin** *(vs SFN, `-0.012`)* | **+0.924** / 0.463 | -0.017 / 0.084 | **+0.941** | **+0.897** / 0.472 | +0.122 / 0.133 |
| `[absent]` **Sulforaphane** *(vs Quer, `-0.012`)* | **+0.889** / 0.539 | +0.025 / 0.077 | **+0.864** | **+0.948** / 0.585 | +0.612 / 0.357 |
| `[absent]` **EGCG** *(vs RA, `+0.567`)* | **+0.809** / 0.503 | +0.437 / 0.317 | **+0.372** | **+0.827** / 0.526 | +0.364 / 0.239 |
| `[seen]` **Retinoic acid** *(vs EGCG, `+0.567`)* | **+0.949** / 0.596 | +0.533 / 0.320 | **+0.416** | **+0.935** / 0.603 | +0.187 / 0.222 |
| `[agly/glyc]` **Quercetin** *(vs Rutin, `+0.582`)* | **+0.922** / 0.496 | +0.572 / 0.330 | **+0.350** | **+0.897** / 0.472 | +0.122 / 0.133 |
| `[agly/glyc]` **Rutin** *(vs Quer, `+0.582`)* | +0.720 / 0.454 | **+0.846** / 0.498 | **-0.126** | **+0.878** / 0.616 | +0.580 / 0.338 |

#### 2.4 Chemistry Triad, 1-NN Baseline & Pathway Check
- **Warhead triad (`Unknown`):** `Sulforaphane (named)` vs `Sulforaphane (Unknown)` `r = +0.948` (`RBO = 0.585`); `Sulforaphane` vs `Iberin` (retains `-N=C=S`) **`r = +0.640`** (`RBO = 0.318`); `Sulforaphane` vs `1-(methylsulfinyl)butane` (warhead deleted) **`r = +0.225`** (`RBO = 0.166`); `Iberin` vs inert analogue `r = +0.379`.
- **1-NN nearest training neighbor:** `EGCG` vs `Gallic acid`: `r = +0.324` named / `+0.227` `Unknown`; `Quercetin` vs `Rutin (trihydrate)`: `r = +0.582` named / `+0.644` `Unknown` (L2 norm `1.777` vs `1.571`).
- **Pre-specified pathway failure:** Under `Retinoic acid` (named & `Unknown`), all `7/7` `RAR_7` genes emit `res = +0.0000` (`0/5` top-200). Under `Quercetin`/`Rutin`, `CYP1A1`, `CYP1B1`, `TIPARP` emit `+0.0000`; `NQO1` is `+0.0109` (`Unknown` Quercetin) vs `-0.0315` (`Rutin`). Under `Sulforaphane`, inducible `NRF2` targets (`NQO1, HMOX1, GCLM, GCLC, TXNRD1, SRXN1, AKR1B10, G6PD`) stay at `0.0000` (mean `NRF2_res = -0.0103`, `0.6/12` top-200). Top-10 residuals are dominated by high-abundance genes (`MYH9, SMAD3, VIM, ENO1, RPS17, FTH1, FTL, GAPDH, MT-CO1, MT-CO3, MT-ND4, IGFBP4`).

---

### Phase 3 + Exploratory Phase 3B (`out/phase3/`, 204 GPU Generations)

#### 3.1 Stage 3 — Stochastic Stability (`20` draws, `temp=0.7`, `cell_idx=0`, `Unknown`) — **PASS**

| Compound (`5.0 uM`, `Unknown`) | Draws (`n`) | Mean Genes | Mean `RBO@200` | `Jaccard@200` | Mean `residual_r` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Resveratrol** *(in-training)* | 20 | 860.8 | **0.584** | 0.515 | **0.833** | **PASS** |
| **Quercetin** *(absent)* | 20 | 642.5 | **0.489** | 0.563 | **0.761** | **PASS** |
| **Sulforaphane** *(absent, extreme OOD)* | 20 | 868.2 | **0.623** | 0.614 | **0.839** | **PASS** |

#### 3.2 Stage 5 — Dose Sweep (`0.01, 0.05, 0.5, 5.0 uM`, `K=4`, `Unknown`) — **PASS on 4/5**

| Compound | `||res||_2` (`0.01 -> 0.05 -> 0.5 -> 5.0 uM`) | Top-100 `|res|` (`0.01 -> 0.05 -> 0.5 -> 5.0`) | `r(0.05, 5.0)` | `r(0.01, 5.0)` | Monotonic (`5 > 0.05`)? |
|---|---|---|---:|---:|---|
| **Retinoic acid** | `1.354 -> 1.378 -> 1.579 -> 1.771` | `0.1197 -> 0.1219 -> 0.1404 -> 0.1463` | +0.147 | +0.190 | **True** |
| **Resveratrol** | `1.231 -> 1.249 -> 1.706 -> 2.055` | `0.1087 -> 0.1100 -> 0.1504 -> 0.1648` | +0.396 | +0.391 | **True** |
| **Quercetin** | `2.086 -> 2.081 -> 2.470 -> 1.734` | `0.1641 -> 0.1644 -> 0.1923 -> 0.1480` | +0.439 | +0.438 | **False** *(peaks at 0.5 uM)* |
| **Sulforaphane** | `1.329 -> 1.285 -> 1.308 -> 1.788` | `0.1199 -> 0.1164 -> 0.1167 -> 0.1511` | +0.386 | +0.410 | **True** |
| **Trametinib** | `1.860 -> 1.757 -> 2.105 -> 2.281` | `0.1501 -> 0.1414 -> 0.1657 -> 0.1745` | +0.657 | +0.641 | **True** |

#### 3.3 Stage 6 — Decoy Null (`3` absent nutraceuticals vs. `20` absent decoys, `Unknown`, `K=3`) — **FAIL**

| Group (`Unknown`, `5.0 uM`, `K=3`) | `||res||_2` | Mean `NRF2_12` `res` | `NRF2` Top-200 `+` | `r` vs. Sulforaphane | `r` vs. Quercetin |
|---|---:|---:|---:|---:|---:|
| **Quercetin** | 1.753 | -0.0457 | 0.00 / 12 | -0.045 | +1.000 |
| **EGCG** | 1.599 | -0.0559 | 0.00 / 12 | +0.101 | +0.703 |
| **Sulforaphane** | 1.687 | -0.0143 | 0.33 / 12 | +1.000 | -0.045 |
| **20 Absent Decoys** *(mean / range)* | — | **-0.0236** (`-0.0505..+0.0184`) | **0.32 / 12** | **+0.266** *(max `+0.678`)* | **+0.303** *(max `+0.789`)* |

- **Mann-Whitney U (`Nutra > Decoys`):** `mean_NRF2_res` `U = 15.0`, **`p = 0.9145`**; `top200_hits` `U = 21.5`, **`p = 0.8009`** -> **FAIL**. Decoys (`Caffeine`, `Theobromine`, `Vanillin`, `Acetaminophen`, `Ibuprofen`, `Ketoprofen`, `Niacinamide`, `Melatonin`, `L-Tryptophan`, `L-Phenylalanine`, `Metformin`, `Atenolol`, `Propranolol`, `Loratadine`, `Cetirizine`, `Famotidine`, `Gabapentin`, `Losartan`, `D-Mannitol`, `Sucrose`) do not collapse to a single vector (`mean r = +0.266..+0.303`).

#### 3.4 Phase 3B (Exploratory) — Combinatorial Synergy & Prompt-Order Audit (`Unknown`, `5+5 uM`, `K=3`)

| Pair (`A + B`, `5+5 uM`) | Order Invariance `r(A+B, B+A)` / `RBO` | Norm `A` / `B` / `A+B` / `Add` | `r(A+B, A)` / `r(A+B, B)` | `r(A+B, A+B add)` | Non-additive `1 - R^2` |
|---|---:|---|---:|---:|---:|
| **Panobinostat + Trametinib** *(pos. ctrl)* | **+0.844** / 0.515 | `2.31 / 2.28 / 2.30 / 3.64` | `+0.493 / +0.719` | +0.764 | 0.417 |
| **Quercetin + Sulforaphane** | **+0.390** / 0.252 | `1.75 / 1.69 / 1.38 / 2.38` | `+0.601 / +0.400` | +0.728 | 0.471 |
| **Quercetin + EGCG** | **+0.918** / 0.557 | `1.75 / 1.60 / 1.71 / 3.09` | `+0.903 / +0.816` | **+0.934** | **0.128** |
| **Resveratrol + Quercetin** | **+0.449** / 0.296 | `2.07 / 1.75 / 1.46 / 2.63` | `+0.615 / +0.371` | +0.731 | 0.466 |

- All 4 pairs show sub-additive norm saturation (`1.38–2.30` vs. `2.38–3.64` additive), and unrelated nutraceutical pairs exhibit severe prompt-order bias (`r = +0.390` to `+0.449`), making order-averaging mandatory for any multi-drug prompt.

---

### Stage 8 — External GEO Validation (`out/geo/`, 7 Series / 21 Contrasts, Zero GPU)

Scored uniformly against `mean_ctrl_CPM >= 1.0` (`11,372–12,205` expressed genes per contrast, `out/geo/stage8_external_validation.csv`, `out/geo/stage8_pathway_geo_vs_cg.csv`):

| GEO Series | Compound (`GEO Dose`) | Cell Line (`n` ctrl/tr) | Matched CG (`Unknown`) | Genes (`N`) | `r` (`pred_lfc`) | `rho` (`pred_lfc`) | `r` (`residual`) | `r` (`mean_delta`) | `Delta r` (`pred - md`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `GSE351741` | Quercetin (`0.1 uM`) | `HCE` (`2/2`) | `Quercetin @ 0.05 uM` | 12,198 | +0.035 | +0.065 | +0.028 | +0.027 | +0.008 |
| `GSE282022` | Quercetin (`50 uM`) | `HCCLM3` (`3/3`) | `Quercetin @ 5 uM` | 11,698 | -0.049 | -0.036 | -0.055 | -0.012 | -0.037 |
| `GSE305867` | EGCG (`40 uM`) | `MDA686TU` (`6/6`) | `EGCG @ 5 uM` | 11,838 | -0.002 | -0.033 | +0.005 | -0.012 | +0.009 |
| `GSE305867` | Resveratrol *(bonus, `15 uM`)* | `MDA686TU` (`6/6`) | `Resveratrol @ 5 uM` | 11,838 | -0.055 | -0.010 | -0.060 | -0.024 | -0.031 |
| `GSE256433` | EGCG (`40 uM`) | `MM.1S` (`3/3`) | `EGCG @ 5 uM` | 11,372 | -0.000 | +0.042 | -0.015 | +0.025 | -0.025 |
| `GSE301803` | EGCG *(primary EpSCs, `2 uM`)* | `EpSCs` (`3/3`) | `EGCG @ 5 uM` | 12,205 | -0.012 | -0.013 | -0.012 | +0.002 | -0.014 |
| `GSE280446` | Sulforaphane (`1 uM`) | `MDA-MB-231` (`3/3`) | `Sulforaphane @ 0.5 uM` | 11,819 | -0.011 | +0.020 | -0.009 | -0.003 | -0.008 |
| `GSE241672` | Sulforaphane (`0.01–10 uM`, 7 doses) | **`A549`** *(`KEAP1`-mut, `4/4`)* | `SFN @ 0.01–5 uM` | 12,194 | `-0.020..+0.063` | `+0.002..+0.074` | `-0.026..+0.036` | `+0.001..+0.075` | **`-0.028..-0.006`** *(7/7 < 0)* |
| `GSE241672` | Sulforaphane (`0.01–10 uM`, 7 doses) | **`MCF7`** *(`KEAP1`-wt, `4/4`)* | `SFN @ 0.01–5 uM` | 12,034 | `+0.041..+0.070` | `+0.028..+0.126` | `+0.018..+0.049` | `+0.040..+0.102` | `-0.032..+0.009` |

- **Benchmark comparison:** Real-world `GSE241672` (`10 uM` Sulforaphane) `A549` vs. `MCF7` correlates at **`r = +0.316`** (`rho = +0.353`, `N = 11,140`), whereas CellGemma's pure `residual_vec` correlates at `-0.060` to `+0.049` across all `21` contrasts and loses to `mean_delta_global` in `17/21`.
- **Biological `KEAP1`/`NRF2` resolution in `GSE241672`:**

| `GSE241672` Sulforaphane Dose (`uM`) | GEO `A549` (`KEAP1`-mut) `NRF2_12` `log2FC` | GEO `MCF7` (`KEAP1`-wt) `NRF2_12` `log2FC` | CellGemma A549 `Unknown` `NRF2_12` `res` / `pred` |
|---:|---:|---:|---:|
| `0.01` | +0.015 | +0.065 | `-0.011 / -0.004` |
| `0.0316` | +0.011 | +0.113 | `-0.010 / -0.004` |
| `0.1` | -0.035 | +0.243 | `-0.010 / -0.004` |
| `0.316` | -0.018 | **+0.481** | `-0.031 / -0.025` |
| `1.0` | +0.023 | **+1.251** | `-0.031 / -0.025` |
| `3.16` | -0.018 | **+2.232** | `-0.010 / -0.004` |
| `10.0` | +0.144 | **+2.494** | `-0.010 / -0.004` |

- Outside A549, CellGemma also misses strong `AHR_4` and `NRF2_12` shifts (`GSE351741` Quercetin `HCE` `AHR_4 = +1.296` vs CG `+0.000`; `GSE282022` Quercetin `HCCLM3` `AHR_4 = -1.902` vs CG `+0.003`; `GSE256433` EGCG `MM.1S` `NRF2_12 = +0.833` vs CG `-0.049`).

---

### Amendment 6 — MCF7 (`KEAP1`-Wildtype) Follow-Up (`out/mcf7/`, 20 GPU Generations)

All `20` generations completed cleanly (`0` truncated/degenerate outputs; `out/mcf7/mcf7_validation_summary.csv`).

#### 6.1 Pathway & Norm Summary (`MCF7` vs. `A549` vs. Real `GSE241672` MCF7 `10 uM`)

| Condition | Cells (`n`) | Mean Genes | `||res||_2` | `NRF2_12` Mean `res` | `NRF2_12` Mean `pred` | `NRF2` Top-200 `+` | `AHR_4` Mean `res` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Real GEO `GSE241672` MCF7 `10 uM` SFN** | 4 | — | — | — | **+2.494** (`log2FC`) | — | **+1.151** (`log2FC`) |
| `MCF7_SFN_Unknown_5uM` | 4 | 857.2 | 1.672 | **+0.0002** | +0.0064 | **0.00 / 12** | -0.0241 |
| `MCF7_SFN_Unknown_0.5uM` | 4 | 895.2 | 2.174 | **-0.0013** | +0.0049 | **0.25 / 12** | -0.0017 |
| `MCF7_SFN_Named_5uM` | 4 | 861.0 | 1.733 | **-0.0041** | +0.0021 | **0.00 / 12** | -0.0243 |
| `MCF7_Quercetin_Unknown_5uM` | 4 | 764.8 | 1.187 | +0.0082 | +0.0144 | 1.00 / 12 | -0.0116 |
| `MCF7_Trametinib_Unknown_5uM` | 2 | 779.5 | 2.243 | +0.0000 | +0.0063 | 0.00 / 12 | +0.0000 |
| `A549bulk_SFN_Unknown_5uM` *(assay bridge)* | 2 | 386.0 | 1.644 | -0.0308 | -0.0250 | 1.50 / 12 | +0.0000 |
| `A549tahoe_SFN_Unknown_5uM` *(Pilot)* | 5 | 675.6 | 1.855 | -0.0103 | -0.0039 | 0.60 / 12 | +0.0000 |
| `A549tahoe_SFN_Unknown_0.5uM` *(Phase 3)* | 4 | 314.2 | 1.308 | -0.0309 | -0.0246 | 0.00 / 12 | +0.0000 |
| `A549tahoe_Quercetin_Unknown_5uM` *(Pilot)* | 5 | 530.6 | 1.771 | -0.0411 | -0.0347 | 0.00 / 12 | +0.0027 |
| `A549tahoe_Trametinib_Unknown_5uM` *(Pilot)* | 5 | 1012.6 | 2.267 | +0.0281 | +0.0346 | 3.20 / 12 | +0.0000 |

- **Per-gene `NRF2_12` reality check:** `10/12` NRF2 genes emit literally `0.0000` residual in both `MCF7_SFN_Unknown_5uM` (`HMOX1 = +0.0009`, `AKR1B10 = +0.0012`) and `MCF7_SFN_Named_5uM` (`NQO1 = -0.0448`, `SLC7A11 = -0.0047`), vs. `+1.667` (`FTH1`) to `+4.773` (`AKR1B10`) in measured `GSE241672` MCF7 `10 uM`.

#### 6.2 External Validation vs. `GSE241672` Sulforaphane RNA-seq

| Condition | GEO Line | Dose (`uM`) | Genes (`N`) | `r` (`pred_lfc`) | `rho` (`pred_lfc`) | `r` (`residual`) | `r` (`mean_delta`) | `Delta r` (`pred - md`) | `NRF2_res` (`top200`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MCF7_SFN_Unknown_0.5uM` | `MCF7` | 0.316 | 12,032 | +0.001 | +0.024 | -0.029 | +0.050 | **-0.049** | -0.0013 (`0.25`) |
| `MCF7_SFN_Unknown_0.5uM` | `MCF7` | 1 | 12,032 | +0.021 | +0.073 | -0.025 | +0.088 | **-0.067** | -0.0013 (`0.25`) |
| `MCF7_SFN_Unknown_5uM` | `MCF7` | 3.16 | 12,032 | +0.040 | +0.095 | -0.005 | +0.070 | **-0.030** | +0.0002 (`0.00`) |
| `MCF7_SFN_Unknown_5uM` | `MCF7` | 10 | 12,032 | +0.066 | +0.125 | +0.001 | +0.102 | **-0.036** | +0.0002 (`0.00`) |
| `MCF7_SFN_Named_5uM` | `MCF7` | 3.16 | 12,032 | +0.040 | +0.091 | -0.001 | +0.070 | **-0.030** | -0.0041 (`0.00`) |
| `MCF7_SFN_Named_5uM` | `MCF7` | 10 | 12,032 | +0.069 | +0.124 | +0.010 | +0.102 | **-0.033** | -0.0041 (`0.00`) |
| `A549bulk_SFN_Unknown_5uM` | `A549` | 3.16 | 12,193 | -0.012 | +0.005 | -0.015 | +0.001 | **-0.013** | -0.0308 (`1.50`) |
| `A549bulk_SFN_Unknown_5uM` | `A549` | 10 | 12,193 | +0.028 | +0.064 | +0.007 | +0.044 | **-0.016** | -0.0308 (`1.50`) |
| `A549tahoe_SFN_Unknown_5uM` | `A549` | 10 | 12,193 | +0.016 | +0.057 | -0.002 | +0.044 | **-0.028** | -0.0103 (`0.60`) |

#### 6.3 Context Conditioning & Assay Bridge
- **Cell-line context switching (`MCF7` vs `A549`):** `MCF7_SFN_Unknown_5uM` vs `A549tahoe` `res_r = +0.019`; vs `A549bulk` `+0.022`; `0.5 uM` `-0.000`; `Quercetin` `+0.015`; `Trametinib` `+0.048`. CellGemma clearly reads MCF7 `Source:` lineage genes and suppresses them (`TFF1 -0.339`, `GREB1 -0.302`, `AGR2 -0.286`, `KRT18 -0.193`, `GATA3 -0.184` in `MCF7_SFN_Unknown_5uM`; `ESR1 -0.248` in `MCF7_SFN_Named_5uM`; `KRT8 -0.476`, `TFF1 -0.387`, `KRT19 -0.372` in `MCF7_Trametinib_Unknown_5uM`).
- **Name invariance inside MCF7:** `MCF7_SFN_Unknown_5uM` vs `MCF7_SFN_Named_5uM` `res_r = +0.743` (`rho = +0.364`).
- **Assay bridge (`A549bulk` vs `A549tahoe`):** `res_r = +0.442` (`lfc_r = +0.703`, `lfc_rho = +0.937`), confirming bulk-to-Tahoe normalization did not break A549 behavior.

---

### Amendment 7 — 70-Compound Substructure Sweep (`out/panel70/`, 128 New + 6 Pilot GPU Generations)

All `128` new generations (`64` compounds x `K=2` A549 cells) passed quality checks (`0/128` degenerate; `mean_genes` `318.0–1007.5`, median `713.2`; `res_norm` `1.285–2.519`, median `2.005`; `cell00` vs `cell01` replicate `residual_r` mean `+0.543`, range `+0.243..+0.757`). Outputs: `out/panel70/panel70_summary.csv` and `out/panel70/panel70_class_summary.csv`.

- **Global Mantel Correlation (`2,415` compound pairs: Morgan Tanimoto vs. CellGemma `residual_r`):** **Pearson `r = +0.2555`**, **Spearman `rho = +0.2151`** (mean pairwise `residual_r = +0.2854`, std `0.2743`, range `-0.224..+0.927`).
- **Correlation with Tahoe Resemblance (`max_tanimoto`, `n = 70`):** `||res||_2` `r = -0.105` (`rho = -0.109`); `NRF2_12` **`r = -0.316` (`rho = -0.470`)**; `AHR_4` `r = +0.058` (`rho = +0.026`); `RAR_7` `r = -0.043` (`rho = +0.032`).

#### 7.1 Tahoe Resemblance Bin Breakdown

| Tahoe Resemblance Bin | Compounds (`n`) | Mean `max_tan` | Mean `||res||_2` | Within-Bin Pair `r` | `NRF2_12` Mean `res` | `AHR_4` Mean `res` | `RAR_7` Mean `res` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bin1_extreme_OOD_<0.20` | 16 | 0.106 | 2.020 | +0.400 | -0.0277 | -0.0005 | +0.0000 |
| `Bin2_mid_OOD_0.20_0.45` | 41 | 0.294 | 1.955 | +0.296 | -0.0388 | -0.0004 | +0.0002 |
| `Bin3_Tahoe_adj_>=0.45` | 10 | 0.600 | 1.863 | +0.452 | -0.0461 | +0.0012 | -0.0001 |
| `Bin4_in_Tahoe_1.0` | 3 | 1.000 | 1.978 | +0.202 | -0.0348 | -0.0020 | +0.0002 |

#### 7.2 Chemical Class Coherence & Pathway Audit

| Chemical Class | `n` | Mean `max_tan` | Mean `||res||_2` | Within-Class Pair `r` | `NRF2_12` Mean `res` | `AHR_4` Mean `res` | `RAR_7` Mean `res` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Flavonols` | 4 | 0.380 | 2.040 | **+0.834** | -0.0505 | +0.0052 | +0.0000 |
| `Flavanones` | 2 | 0.477 | 1.841 | **+0.796** | -0.0411 | +0.0000 | -0.0018 |
| `Flavones` | 4 | 0.417 | 2.171 | **+0.771** | -0.0558 | -0.0003 | +0.0016 |
| `Curcuminoids & Phenolic Acids` | 5 | 0.466 | 1.675 | **+0.691** | -0.0512 | +0.0014 | +0.0000 |
| `Allium Downstream Sulfides` | 5 | 0.107 | 2.098 | +0.454 | -0.0144 | -0.0017 | +0.0000 |
| `Anthocyanidins` | 4 | 0.246 | 1.988 | +0.407 | -0.0334 | -0.0029 | -0.0003 |
| `Allium Cysteine Sulfoxides` | 5 | 0.237 | 1.772 | +0.385 | -0.0271 | +0.0010 | +0.0000 |
| `Allium Thiosulfinates` | 7 | 0.106 | 2.007 | +0.371 | -0.0296 | +0.0001 | +0.0000 |
| `Cruciferous ITCs & Indoles` | 8 | 0.169 | 1.906 | +0.301 | -0.0373 | +0.0000 | +0.0000 |
| `Alkaloids, Terpenoids & Specialty` | 13 | 0.498 | 1.954 | +0.287 | -0.0383 | -0.0005 | -0.0007 |
| `Isoflavones & Gut Metabolites` | 9 | 0.318 | 2.027 | +0.240 | -0.0369 | -0.0040 | +0.0017 |
| `Flavan-3-ols` | 2 | 0.257 | 1.806 | +0.019 | -0.0467 | +0.0014 | -0.0010 |
| `Stilbenoids` | 2 | 0.815 | 2.146 | -0.035 | -0.0316 | +0.0051 | +0.0000 |

#### 7.3 Allium 17-Compound Ladder & Attractor Flips
- **Universal pathway blindness (`0/70`):** `69/70` compounds have `nrf2_mean_res <= 0` (max `+0.01035` `Ajoene`; max `top200` `1.0/12` `Hydroxytyrosol`). `AHR_4` peaks at `+0.01202` (`Apigenin`, max `0.5/4`), and `RAR_7` peaks at `+0.00905` (`Ellagic acid`, max `0.5/7`).
- **Allium 17-compound sulfur SAR ladder:** Within-subclass `r = +0.394` (`41` pairs) vs. between-subclass `r = +0.375` (`95` pairs) — inert precursors (`Cysteine Sulfoxides`, within `+0.385`), reactive `Thiosulfinates` (`+0.371`), and `Downstream Sulfides` (`+0.454`) fail to separate (`between r = +0.319..+0.399`), correlating broadly with `Sulforaphane` (`+0.423`, `+0.475`, `+0.560`).
- **Bimodal attractor flips:** Predictions across the 70 compounds largely toggle between two near-orthogonal high-abundance gene modes (`SMAD3/NRIP1/MSN` up vs. `VIM/MT2A/RPS6` up). Close analogs frequently snap across modes: `Pterostilbene` (`max_tan = 0.630` to `Resveratrol`) correlates at `r = -0.035` with `Resveratrol` (`+0.675` with `Quercetin`); `Beta-Carotene` (`0.800` to `Retinoic acid`) correlates at `r = +0.135` with `Retinoic acid` (`+0.639` with `Sulforaphane`), while `Zeaxanthin` (`0.480`) hits `+0.820` with `Retinoic acid`; and `PEITC` (`r_vs_SFN = -0.009`, `r_vs_Quercetin = +0.704`) breaks from the other `7` `Cruciferous ITCs & Indoles` (`r_vs_SFN = +0.408..+0.624`).

---

## 4. Synthesis, Limitations & Methodological Lessons

### What CellGemma Gets Right vs. Where It Fails
- **What works:** Token-level SMILES parsing (strong RDKit preference over Kekule), structure-over-name dominance in conflict prompts, warhead ablation sensitivity (`-N=C=S`), stochastic rank stability under recommended sampling, dose-dependent norm scaling across Tahoe's trained range, global polyphenol scaffold clustering, and cell-type recognition from `Source:` expression context.
- **What fails:** Recovery of canonical drug-inducible pathways (`RAR_7`, `AHR_4`, `NRF2_12`) even for in-training positive controls (`Retinoic acid`) and `KEAP1`-wildtype cells (`MCF7`), subclass SAR discrimination across reactive vs. inert organosulfurs, smooth continuous SAR transitions without bimodal flips, and external RNA-seq generalization (`17/21` Stage 8 contrasts and `9/9` Amendment 6 contrasts lose to the zero-output `mean_delta_global` baseline).

### Study Limitations
1. **Single decoder (`tahoe`):** Only the `tahoe` `ExpressionDecoder` was evaluated; the `k562` decoder was not tested.
2. **Cancer lines & in vitro concentrations:** Tahoe-100M profiles 50 cancer cell lines (`0.05–5.0 uM`); bundled controls are `A549` (`100` cells), supplemented in Amendment 6 by `4` `MCF7` and `2` `A549` bulk RNA-seq replicates from `GSE241672`.
3. **Sample counts per prompt:** Pilot (`K=5`), Stage 5 (`K=4`), Stage 6/3B (`K=3`), and Panel70 (`K=2`) used fixed small cell pools due to GPU compute constraints, though Stage 3 (`20` draws) confirmed high within-cell reproducibility (`residual_r = 0.761–0.839`) and Panel70 `cell00`/`cell01` pairs averaged `residual_r = +0.543`.
4. **Exploratory combinations:** Phase 3B tested multi-drug prompts on a single-drug-trained decoder and is explicitly labeled exploratory.

### 5 Methodological Lessons for Auditing Virtual-Cell LLMs
1. **Subtract the mean-shift prior first.** Static dataset priors (`mean_delta_global`) explain `r = 0.12–0.37` of measured Tahoe variance and beat CellGemma on `17/21` external contrasts; raw `predicted_lfc` correlations hide model failure unless `residual_vec` is scored separately.
2. **Audit exact SMILES canonicalization before inference.** Feeding Tahoe's stored Kekule SMILES instead of `engine.py`'s RDKit aromatic SMILES drops performance ~2x (`+0.158` vs. `+0.303`) and collapses `Resveratrol` to `-0.026`.
3. **Use symmetric name-vs-structure swaps + `Unknown` masking.** Without masking `Drug name: Unknown` and crossing mismatched names and structures, literature memorization and SMILES parsing cannot be separated.
4. **Verify cell-line genetics (`KEAP1` in `A549`) against independent RNA-seq.** Checking `GSE241672` resolved why `A549` itself fails to induce `NRF2`—and then testing `KEAP1`-wildtype `MCF7` proved the model still misses `NRF2` even when the pathway is biologically intact.
5. **Test prompt-order invariance on multi-drug queries.** Order flips (`A+B` vs. `B+A`) drop correlation as low as `r = +0.390` for unrelated nutraceutical pairs.

---

## 5. Repository Map & Reproduction

### Environment
Isolated Python `3.9.7` venv (`.venv`) locked in [`requirements.lock`](requirements.lock) (`numpy==2.0.2`, `pandas==2.3.3`, `rdkit==2025.9.2`, `duckdb==1.4.5`, `pyarrow==21.0.0`, `requests==2.32.5`). Run all local scoring scripts with `-I` (isolated mode).

### Directory & Key Artifacts Inventory
- **Root docs & archives:** [`PREREGISTRATION.md`](PREREGISTRATION.md), [`RESULTS.md`](RESULTS.md), [`SESSION_NOTES.md`](SESSION_NOTES.md), [`REVIEW_REQUEST.md`](REVIEW_REQUEST.md), [`requirements.lock`](requirements.lock), and raw GPU tarballs (`pilot_out.tar.gz`, `phase3_out.tar.gz`, `mcf7_out.tar.gz`, `panel70_out.tar.gz`, `out.zip`).
- **`data/`:** `cellgemma_assets/mean_delta_global.json`, `geo/` (downloaded matrices + `hgnc_complete_set.txt`), `raw/`.
- **`out/` top-level:** `chemical_distance.csv`, `tahoe_compounds.csv`, `tahoe_nn_baseline.csv`, `noise_ceiling.csv`, `mean_shift_baseline.csv`, `exploratory_nutraceutical_panel.csv` (`70` compounds), `ground_truth/` (`12` Tahoe DE CSVs).
- **`out/pilot/` (`220` pairs):** `pilot_manifest.csv`, `tahoe_genes.json`, `raw/*.{json,npz}`.
- **`out/phase3/` (`204` pairs):** `phase3_manifest.csv`, `stage3_stability.csv`, `stage5_dose.csv`, `stage6_decoys.csv`, `phase3b_synergy.csv`, `raw/*.{json,npz}`.
- **`out/geo/` (`21` contrasts):** `geo_candidates.csv`, `stage8_external_validation.csv`, `stage8_pathway_geo_vs_cg.csv`.
- **`out/mcf7/` (`20` pairs):** `mcf7_controls.json`, `mcf7_manifest.csv`, `mcf7_validation_summary.csv`, `raw/*.{json,npz}`.
- **`out/panel70/` (`128` new pairs):** `panel70_manifest.csv`, `panel70_summary.csv`, `panel70_class_summary.csv`, `raw/*.{json,npz}`.

### Scripts (`scripts/`)

| Script | Purpose | Hardware |
|---|---|---|
| `00_check_env.py`, `01_doses_and_targets.py`, `02_chemical_distance.py`, `03_probe_de_schema.py` | Stage 0–1 env, Tahoe dose/metadata audit, Morgan Tanimoto distances | Zero GPU |
| `04_locate_drug_files.py` | Legacy parquet footer probe (archived/abandoned after `/filter` discovery) | Zero GPU |
| `05_pull_ground_truth.py`, `05b_pull_pilot_controls.py` | Anonymous Tahoe `/filter` DESeq2 ground-truth pulls (`out/ground_truth/`) | Zero GPU |
| `06_noise_ceiling.py`, `06b_pilot_controls_check.py` | Phase 1 noise ceiling & `mean_delta_global` baseline | Zero GPU |
| `07_pilot_killswitch.py` | Phase 2 GPU inference (`220` generations -> `out/pilot/raw/`) | RTX 4090 |
| `08_score_pilot.py`, `08b_pilot_deepdive.py` | SMILES format, Stage 2, Stage 4 swaps, chemistry triad, pathway checks | Zero GPU |
| `09_phase3_sweep.py` | Phase 3 + 3B GPU inference (`204` generations -> `out/phase3/raw/`) | RTX 4090 |
| `10_score_phase3.py` | Stage 3 stability, Stage 5 dose, Stage 6 decoys, Phase 3B synergy/order | Zero GPU |
| `11_build_nutraceutical_panel.py` | Builds and RDKit-validates `out/exploratory_nutraceutical_panel.csv` (`70` compounds) | Zero GPU |
| `12_screen_geo.py`, `13_run_stage8_geo.py` | GEO metadata screening & Stage 8 uniform CPM validation (`out/geo/`) | Zero GPU |
| `14_mcf7_sweep.py` | Amendment 6 control prep (`--prep-controls`) & GPU inference (`20` gens -> `out/mcf7/raw/`) | Zero GPU / RTX 4090 |
| `15_score_mcf7.py` | Amendment 6 MCF7 vs. `GSE241672` & A549 context-shift scoring | Zero GPU |
| `16_panel70_sweep.py` | Amendment 7 GPU inference (`128` new gens -> `out/panel70/raw/`) | RTX 4090 |
| `17_score_panel70.py` | Amendment 7 Mantel test, resemblance bins, class coherence, Allium SAR | Zero GPU |

### Zero-GPU Local Reproduction Commands
```bash
# Phase 1
python -I scripts/06_noise_ceiling.py out/ground_truth out data/cellgemma_assets/mean_delta_global.json
python -I scripts/06b_pilot_controls_check.py out/ground_truth data/cellgemma_assets/mean_delta_global.json

# Phase 2
python -I scripts/08_score_pilot.py out/pilot out/ground_truth rdkit
python -I scripts/08b_pilot_deepdive.py out/pilot

# Phase 3 + Exploratory 3B
python -I scripts/10_score_phase3.py out/phase3 out/pilot

# Stage 8 External GEO Validation
python -I scripts/12_screen_geo.py out/geo
python -I scripts/13_run_stage8_geo.py data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json out/geo

# Amendment 6 (MCF7 KEAP1-Wildtype)
python -I scripts/15_score_mcf7.py out/mcf7 data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json

# Amendment 7 (70-Compound Sweep)
python -I scripts/17_score_panel70.py out/exploratory_nutraceutical_panel.csv out/panel70 out/pilot
```

---

## 6. Website, Blog & Technical Report Handoff Guide (for Claude Opus 5.5)

This section provides a ready-to-use blueprint for adapting this repository into a public technical report, engineering blog post, or interactive web essay.

### Suggested Narrative Arcs
- **Option A — Long-Form Technical Report (for ML/CompBio Practitioners):**
  1. *The Hook:* Why benchmark Pearson scores (`0.26–0.56`) on virtual-cell LLMs can hide constant mean-shift priors (`mean_delta_global`).
  2. *Pre-Registration & Adversarial Controls:* How `A`, `B_same`, `B_cross`, `C`, RDKit vs. Kekule SMILES verification, and symmetric name-vs-structure swaps isolate real model behavior.
  3. *The Paradox (Internal Gates Pass):* Stage 4 swap margin (`+0.641`), warhead ablation (`+0.640 -> +0.225`), Stage 3 stability (`RBO = 0.489–0.623`), Stage 5 dose response (`4/5`), and `MCF7` context switching (`r = +0.015..+0.048` vs `A549`).
  4. *The Collapse (Biology & External Generalization Fail):* `0.0000` on `RAR_7`/`NRF2_12`/`AHR_4`, Stage 6 decoy failure (`p = 0.915`), Stage 8 GEO external failure (`17/21` lose to `mean_delta_global`), Amendment 6 `KEAP1`-wildtype `MCF7` falsification (`NRF2_res = +0.0002` vs `+2.494` real), and Amendment 7 `Panel70` bimodal attractor flips (`0/70` pathways, Allium `within +0.394` vs `between +0.375`).
  5. *Takeaways for Virtual-Cell Benchmarking:* The 5 methodological lessons in Section 4.

- **Option B — Accessible Blog Post (for Food Science, Biotech & AI Readers):**
  1. *Opening:* Can an open-weights "virtual cell" AI predict how broccoli (sulforaphane), green tea (EGCG), turmeric (curcumin), or garlic affect human cells?
  2. *The Clever Test (and the Trap):* Explain the "fake name + real chemical structure" swap test and why checking whether the AI beats a dumb constant average matters.
  3. *Wait—Could It Be the Cells' Fault? (The `A549` vs. `MCF7` Detective Story):* Walk through discovering the broken `KEAP1` gene in `A549` lung cells, checking real `GSE241672` `MCF7` data, and running the `MCF7` follow-up where CellGemma switched cell types cleanly yet still missed the `+2.494` antioxidant surge.
  4. *70 Food Molecules & The "Two-Template" Problem:* Show how flavonoids cluster nicely, garlic sulfur chemistry blurs together, and `Pterostilbene`/`Beta-Carotene` flip unpredictably.
  5. *What This Means:* Why virtual-cell models today are promising pattern routers rather than wet-lab replacements—and why pre-registered falsification audits are essential.

### 6 Recommended Charts (Mapped to Exact Source Files)

| Chart | Visual Type | Source File & Key Columns | Story It Tells |
|---|---|---|---|
| **1. Name vs. Structure Swap** | Paired horizontal bar / dumbbell chart | `RESULTS.md` §2.3 (10 pairs: `Swap follows SMILES` vs `Swap follows NAME`, `Unknown+SMI` vs `Name-only`) | Proves CellGemma reads SMILES strings (`+0.641` margin) rather than memorizing names (`Rutin` is the lone exception). |
| **2. External GEO vs. `mean_delta_global`** | Forest / paired dot plot | `out/geo/stage8_external_validation.csv` (`r_predicted_lfc`, `r_residual`, `r_mean_delta_global`, `delta_r_pred_minus_md`) | Shows `r_residual ≈ 0` and `delta_r < 0` on `17/21` contrasts vs. real-world `A549↔MCF7` `r = +0.316`. |
| **3. The `KEAP1` / `MCF7` Resolution** | Dose-response line + bar comparison | `out/geo/stage8_pathway_geo_vs_cg.csv` (`GSE241672` `A549` vs `MCF7` `NRF2_12`) + `out/mcf7/mcf7_validation_summary.csv` (`cg_nrf2_mean_res`, `delta_r_pred_minus_md`) | Visually settles the `A549` excuse: real `MCF7` hits `+2.494` `log2FC`, while CellGemma `MCF7` stays at `+0.0002` (`10/12` genes `= 0.0000`). |
| **4. 70-Compound Mantel & Attractor Map** | Scatter (`Tanimoto` vs `res_r`) + 2D cluster/heatmap (`r_vs_retinoic_acid`, `r_vs_resveratrol`, `r_vs_quercetin`, `r_vs_sulforaphane`) | `out/panel70/panel70_summary.csv` | Shows global `r = +0.2555` structure coupling alongside the sharp bimodal flips (`Pterostilbene`, `Beta-Carotene`, `PEITC`). |
| **5. Chemical Class Coherence vs. Pathway Silence** | Dual-panel bar chart (`mean_within_pair_r` & `mean_nrf2_res`) | `out/panel70/panel70_class_summary.csv` | Contrasts tight polyphenol clustering (`Flavonols +0.834`, `Flavanones +0.796`) with universal negative/zero `NRF2_12` (`Corr(Tan, NRF2) = -0.316`). |
| **6. Phase 3B Prompt-Order & Sub-Additivity** | Slope / grouped bar chart | `out/phase3/phase3b_synergy.csv` (`order_r`, `norm_A/B/AB/add`) | Illustrates sub-additive norm saturation and why prompt order (`A+B` vs `B+A`) must be averaged. |

### Non-Negotiable Accuracy Checkpoints Before Publishing
- Always distinguish **pure LLM `residual_vec`** from **total `predicted_lfc`** (which embeds `mean_delta_global.json`).
- Keep the **Declared Scope & Non-Claims** boundary prominent: no health, dietary, or clinical efficacy claims may be inferred from any output.
- Report **both** the Amendment 2 and Amendment 3 Phase 1 noise-ceiling verdicts and disclose the timing of Amendment 3 and the Phase 2 `temperature=0.0` repetition-loop restart.
- Cite exact sample counts (`K=2` to `K=5` cells depending on stage) and label `0.01 uM` and Phase 3B combinations as out-of-domain / exploratory.
