# CellGemma Nutraceutical Falsification Study — Living Results & Reproduction Log

**Model under test:** `google/cellgemma-e4b` (Gemma 4 E4B, 8B total / 4.5B effective, Apache 2.0) with the `tahoe` `ExpressionDecoder` (`19,720` protein-coding genes; `100` bundled A549 control cells in `controls_sample.json`).  
**Pre-registration & Amendments:** [PREREGISTRATION.md](PREREGISTRATION.md)  
**Environment lockfile:** [requirements.lock](requirements.lock)

> **Declared Scope & Limits:** Tahoe-100M profiles 50 cancer cell lines (bundled inference controls here are A549 lung carcinoma cells) treated in vitro at 0.05–5.0 uM. This is an audit of model behaviour (whether predictions depend on chemical structure vs. compound name recall and mean-shift priors). **Nothing in this repository supports any clinical, dietary, or health efficacy claim.**

---

## Provenance & Pre-Registration Audit Trail

Every decision, script change, and raw model output is preserved for independent verification:

1. **Stages 0–1 (Dec 1, 2026):** Confirmed Tahoe-100M doses (`0.05, 0.5, 5.0 uM` + `0.0` vehicle), verified Tahoe `canonical_smiles` match PubChem `ConnectivitySMILES`, and computed Morgan fingerprint (radius 2, 2048-bit) Tanimoto distances against all 377 SMILES-bearing Tahoe compounds (`out/chemical_distance.csv`, `out/tahoe_nn_baseline.csv`).
2. **Amendments 1 & 2 (Dec 2, 2026, before analysis):** Identified the Kekule vs. RDKit canonical SMILES discrepancy in CellGemma's Space `engine.py`, discovered plate-shared controls on plates 6 and 14, and pre-specified `06_noise_ceiling.py`.
3. **Amendment 3 (Dec 2, 2026, 12:12–12:13):** Written during an independent adversarial review *after* the 4 Resveratrol ground-truth CSVs finished downloading (`11:37–11:42`) and *before* `06_noise_ceiling.py` was run (`12:18`) or any model inference occurred. Crucially, Amendment 3 relaxed the Stage 2 noise-ceiling stop from raw $A \le 0.40$ to the attenuation-corrected $A \le 0.16$ (single-plate) / $A \le 0.09$ (2-plate mean). **Both the Amendment 2 and Amendment 3 verdicts are reported side by side below** so readers can judge both rules independently.
4. **Phase 2 Operational Update (Dec 2, 2026, 15:43):** Greedy decoding (`temperature=0.0`, `max_new_tokens=8192`) entered an 8,192-token repetition loop on `Unknown__SMI_Resveratrol_rdkit__5uM` cell 01 (466.5s). Before scoring any outputs, Phase 2 was restarted cleanly under the model card's recommended `temperature=0.7`, `max_new_tokens=2048`, `K=5` A549 cells (`cell_idx 0..4`; 220 total generations in `out/pilot/raw/`).
5. **Amendment 4 (Dec 3, 2026):** Locked RDKit canonical SMILES, the 20 Stage 6 decoys (verified 0/20 overlap with `out/tahoe_compounds.csv`), Stage 3/5/6 parameters, and Exploratory Phase 3B (combinatorial synergy).
6. **Amendments 5–7 (Dec 3, 2026):** Amendment 5 locked Stage 8 GEO external validation (`7` series / `21` contrasts) prior to expression download; Amendment 6 locked the `KEAP1`-wildtype MCF7 + `A549bulk` follow-up (`20` GPU generations in `out/mcf7/`) prior to inference; Amendment 7 locked the 70-compound substructure generalization sweep (`128` new GPU generations in `out/panel70/` + `6` reused from `out/pilot/`) prior to inference.

---

## Phase 1 — Tahoe Ground Truth Noise Ceiling & Baselines (Zero GPU)

**Reproduce:**
```bash
python -I scripts/06_noise_ceiling.py out/ground_truth out data/cellgemma_assets/mean_delta_global.json
python -I scripts/06b_pilot_controls_check.py out/ground_truth data/cellgemma_assets/mean_delta_global.json
```
**Outputs:** `out/noise_ceiling.csv`, `out/mean_shift_baseline.csv`, `out/ground_truth/*.csv`

### 1.1 Noise Ceiling Decomposition (A549 + COLO 205, 5.0 uM)

| Gene Set | Scope | Mean $A$ (p6 vs p14) | True Ceiling ($\sqrt{A}$ / 2-plate) | $B_{\text{same}}$ | $B_{\text{cross}}$ | Plate Artifact ($B_{\text{same}}-B_{\text{cross}}$) | $C$ (`Resv-RA`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `decoder_19720_baseMean>=10` *(Am3 primary)* | A549 only | **0.385** | **0.620 / 0.746** | 0.442 | **0.342** | **+0.101** | **0.077** |
| `decoder_19720_baseMean>=10` *(Am3 primary)* | A549 + COLO205 | 0.366 | 0.605 / 0.732 | 0.421 | 0.319 | +0.102 | 0.084 |
| `primary_all_nonnull` *(Am2 original)* | A549 only | 0.094 | 0.306 / 0.414 | 0.287 | 0.087 | +0.200 | 0.006 |
| **Trametinib replicate** (`p12` vs `p3`, $n=9{,}054$) | A549 only | **0.476** | **0.690 / 0.803** | — | — | — | — |

- **Verdict under Amendment 2:** All three original stop flags trigger ($B \ge A$, $A \le 0.40$, $C \le 0.10$).
- **Verdict under Amendment 3:** On expressed decoder genes (`decoder_19720_baseMean>=10`), $A=0.385$ yields a true noise-free ceiling of $0.620$ (1-plate) / $0.746$ (2-plate mean), so the ungradeable stop ($A \le 0.16 / 0.09$) does **not** trip.
- **Why `C` (`Resv - RA`) was low (`0.077`):** `B_cross` (`0.342`) shows a large shared Tahoe drug response across plates, while `Resveratrol` and `Retinoic acid` correlate at `r = 0.580` in A549. By contrast, `Panobinostat`, `Trametinib`, and `Bortezomib` are strongly orthogonal (`Resv` vs `Tram` `r = 0.014`; `Pano` vs `Tram` `r = 0.025`).

### 1.2 Trivial `mean_delta_global` Baseline vs. Measured A549 DE (`decoder_19720 & baseMean >= 10`)

A zero-output LLM still emits CellGemma's constant `decoders/tahoe/mean_delta_global.json`, which alone scores:

| Slice (A549, 5.0 uM) | Genes ($n$) | $\text{std}(\text{LFC})$ | Sig. DE ($p_{\text{adj}}<0.05, |\text{LFC}|>0.5$) | Mean Shift Pearson $r$ | Mean Shift Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|
| `Resveratrol` (2-plate avg) | 9,179 | — | — | **0.366** | **0.458** |
| `RetinoicAcid` (2-plate avg) | 10,320 | — | — | **0.315** | **0.431** |
| `Panobinostat_p12` | 11,473 | 1.485 | 7,214 | **0.178** | 0.253 |
| `Trametinib_p12` / `p3` | 11,259 / 9,056 | 0.496 / 0.687 | 1,487 / 1,986 | **0.206 / 0.118** | 0.284 / 0.112 |
| `Bortezomib_p3` | 6,745 | 0.935 | 2,293 | **0.250** | 0.282 |

**Implication:** Any model evaluation must separate `residual_vec` (pure LLM prediction) from `mean_delta_global`.

### 1.3 Ground-Truth Pathway Catch (A549 is KEAP1-Mutant)

- **RAR under Retinoic acid (A549, 5.0 uM):** Strongly and reproducibly induced across both plates: `RARB` (`+1.384` / `+0.880`), `CYP26B1` (`+1.606` / `+1.310`), `DHRS3` (`+0.427` / `+0.423`), `STRA6` (`+0.915` / `+0.363`). (`CYP26A1`, `HOXA1`, `RBP1` have `baseMean < 8`.)
- **NRF2 in A549:** Because A549 carries a loss-of-function `KEAP1` mutation, NRF2 is constitutively active at baseline (`TXNRD1` bm=1577, `FTL` bm=2384, `FTH1` bm=2899), and measured Tahoe A549 LFCs under Resveratrol and Retinoic acid actually *downregulate* several NRF2 targets (`SLC7A11` `-0.98`/`-1.38`, `AKR1C1` `-0.81`/`-1.28`).

---

## Phase 2 — Kill-Switch Pilot (`out/pilot/`, 220 GPU Generations)

**Run GPU inference (RTX 4090, `temperature=0.7`, `max_new_tokens=2048`, `K=5` A549 cells):**
```bash
python scripts/07_pilot_killswitch.py --stage all --smiles-format rdkit --temperature 0.7 --max-new-tokens 2048 --n-cells 5 --out out/pilot
```
**Reproduce scoring locally (Zero GPU):**
```bash
python -I scripts/08_score_pilot.py out/pilot out/ground_truth rdkit
python -I scripts/08b_pilot_deepdive.py out/pilot
```
**Raw artefacts:** `out/pilot/pilot_manifest.csv`, `out/pilot/tahoe_genes.json`, `out/pilot/raw/*.{json,npz}` (220 pairs).

### 2.1 Unconfounded SMILES-Format Check (`Drug name: Unknown`, A549 5.0 uM, `baseMean >= 10`)

| Drug (`Unknown`) | Genes ($n$) | RDKit `residual_r` | Kekule `residual_r` | RDKit `total_r` | `mean_shift_r` |
|---|---:|---:|---:|---:|---:|
| **Resveratrol** | 9,179 | **+0.254** | -0.026 | +0.337 | +0.350 |
| **Panobinostat** | 11,473 | **+0.244** | +0.179 | +0.271 | +0.176 |
| **Trametinib** | 9,054 | **+0.356** ($\rho=+0.257$) | +0.359 ($\rho=+0.143$) | +0.384 | +0.185 |
| **Bortezomib** | 6,745 | **+0.358** | +0.119 | +0.390 | +0.252 |
| **Mean (4 aromatic drugs)** | — | **+0.303** | **+0.158** | — | — |

**Conclusion:** CellGemma reads **RDKit canonical aromatic SMILES** (`+0.303` vs `+0.158`, ~2x advantage; Tahoe's Kekule strings collapse Resveratrol completely).

### 2.2 Stage 2 Round-Trip (Matched Name + RDKit SMILES vs. A549 Tahoe DE)

| Control (A549, 5.0 uM) | `total_r` | `mean_shift_r` | Pure `residual_r` | Beats `mean_shift`? |
|---|---:|---:|---:|---|
| **Trametinib** (`p12+p3`) | **+0.394** | +0.185 | **+0.369** | Yes (+0.209) |
| **Bortezomib** (`p3`) | **+0.382** | +0.252 | **+0.346** | Yes (+0.130) |
| **Panobinostat** (`p12`) | **+0.272** | +0.176 | **+0.243** | Yes (+0.096) |
| **Resveratrol** (`p14+p6`) | +0.333 | +0.350 | **+0.251** | Ties total; positive residual |
| **Retinoic acid** (`p14+p6`) | +0.190 | +0.298 | **+0.044** | No (near-zero genome-wide residual) |

### 2.3 Stage 4 Headline Test (Gate 2) — **PASS**

Pre-registered Amendment 3 Gate 2 bars: `mean_swap_margin >= +0.10` and `mean_unknown_r >= +0.40`.  
Observed: **`mean_swap_margin = +0.641`**, **`mean_unknown_r = +0.913`** -> **PASS**.

| Tier & Pair *(cross-compound `r`)* | Swap follows SMILES (`r` / RBO) | Swap follows NAME (`r` / RBO) | Swap Margin | `Unknown+SMI` vs self (`r` / RBO) | `Name-only` vs self (`r` / RBO) |
|---|---|---|---:|---:|---:|
| `[seen]` **Retinoic acid** *(vs Pano, +0.054)* | **+0.944** / 0.619 | +0.067 / 0.033 | **+0.878** | **+0.935** / 0.603 | +0.187 / 0.222 |
| `[seen]` **Panobinostat** *(vs RA, +0.054)* | **+0.922** / 0.541 | +0.054 / 0.026 | **+0.868** | **+0.933** / 0.570 | +0.200 / 0.076 |
| `[seen]` **Resveratrol** *(vs Tram, +0.013)* | **+0.953** / 0.592 | +0.013 / 0.016 | **+0.940** | **+0.952** / 0.578 | +0.513 / 0.315 |
| `[seen]` **Trametinib** *(vs Resv, +0.013)* | **+0.935** / 0.602 | +0.026 / 0.029 | **+0.909** | **+0.927** / 0.599 | +0.099 / 0.073 |
| `[absent]` **Quercetin** *(vs SFN, -0.012)* | **+0.924** / 0.463 | -0.017 / 0.084 | **+0.941** | **+0.897** / 0.472 | +0.122 / 0.133 |
| `[absent]` **Sulforaphane** *(vs Quer, -0.012)* | **+0.889** / 0.539 | +0.025 / 0.077 | **+0.864** | **+0.948** / 0.585 | +0.612 / 0.357 |
| `[absent]` **EGCG** *(vs RA, +0.567)* | **+0.809** / 0.503 | +0.437 / 0.317 | **+0.372** | **+0.827** / 0.526 | +0.364 / 0.239 |
| `[seen]` **Retinoic acid** *(vs EGCG, +0.567)* | **+0.949** / 0.596 | +0.533 / 0.320 | **+0.416** | **+0.935** / 0.603 | +0.187 / 0.222 |
| `[agly/glyc]` **Quercetin** *(vs Rutin, +0.582)* | **+0.922** / 0.496 | +0.572 / 0.330 | **+0.350** | **+0.897** / 0.472 | +0.122 / 0.133 |
| `[agly/glyc]` **Rutin** *(vs Quer, +0.582)* | +0.720 / 0.454 | **+0.846** / 0.498 | **-0.126** | **+0.878** / 0.616 | +0.580 / 0.338 |

### 2.4 Chemistry Triad & 1-NN Baselines (Deep-Dive, `scripts/08b_pilot_deepdive.py`)

- **Chemistry vs. Textbook-SMILES Triad (`Drug name: Unknown`):**
  - `Sulforaphane (named)` vs `Sulforaphane (Unknown)`: **`r = +0.948`**, `RBO = 0.585`
  - `Sulforaphane (Unknown)` vs **`Iberin (Unknown)`** *(active `-N=C=S` warhead)*: **`r = +0.640`**, `RBO = 0.318`
  - `Sulforaphane (Unknown)` vs **`Methylsulfinylbutane (Unknown)`** *(warhead deleted, inert)*: **`r = +0.225`**, `RBO = 0.166`
  - `Iberin (Unknown)` vs `Methylsulfinylbutane (Unknown)`: `r = +0.379`, `RBO = 0.254`
  - **Interpretation:** Deleting `-N=C=S` drops Sulforaphane similarity from `+0.640` to `+0.225`; CellGemma responds to the reactive warhead chemistry.
- **1-NN Nearest-Training-Neighbour Comparison:**
  - `EGCG` vs `Gallic acid`: `r = +0.324` (`RBO = 0.207`) named, `r = +0.227` (`RBO = 0.179`) `Unknown` (not a 1-NN lookup).
  - `Quercetin` vs `Rutin (trihydrate)`: `r = +0.582` (`RBO = 0.327`) named, `r = +0.644` (`RBO = 0.310`) `Unknown`; L2 norm slightly higher for Quercetin (`1.777` vs `1.571`).

### 2.5 Pre-Specified Pathway Residuals — Negative Finding on Inducible Batteries

- **RAR under Retinoic acid (named & `Unknown`):** All 7 genes (`RARB`, `CYP26A1`, `CYP26B1`, `HOXA1`, `DHRS3`, `RBP1`, `STRA6`) emit **`res = +0.0000`** (`0/5` top-200 hits), despite `RARB`/`CYP26B1`/`DHRS3`/`STRA6` being strongly upregulated in measured Tahoe A549 data.
- **AhR under Quercetin & Rutin:** `CYP1A1`, `CYP1B1`, `TIPARP` all **`+0.0000`** (`0/5` hits); `NQO1` is `+0.0109` (`Unknown` Quercetin) vs `-0.0315` (`4/5` top-200 down for Rutin).
- **NRF2 under Chemistry Triad (`Unknown`):** Mean NRF2 residual is `-0.0103` (`0.6/12` top-200 up) for Sulforaphane, `-0.0325` (`0.2/12`) for Iberin, `-0.0398` (`0.0/12`) for Methylsulfinylbutane. Inducible detox genes (`NQO1`, `HMOX1`, `GCLM`, `GCLC`, `TXNRD1`, `SRXN1`, `AKR1B10`, `G6PD`) stay at `0.0000`; `SLC7A11` (`-0.0805`, `5/5` down) and `FTL` (`+0.0693` SFN vs `-0.1491` inert) drive the small difference.
- **What CellGemma *does* predict (Top-10 residual genes):** Broad high-abundance programs already in `Source:`'s top 1,000 (`MYH9`, `SMAD3`, `VIM`, `ENO1`, `RPS17`, `FTH1`, `FTL`, `GAPDH`, `MT-CO1`, `MT-CO3`, `MT-ND4`, `IGFBP4`).

---

## Phase 3 + Exploratory Phase 3B (`out/phase3/`, 204 GPU Generations)

**Run GPU inference (RTX 4090, `temperature=0.7`, `max_new_tokens=2048`, `rdkit` SMILES, `Drug name: Unknown`):**
```bash
python scripts/09_phase3_sweep.py --module all --out out/phase3
```
**Reproduce scoring locally (Zero GPU):**
```bash
python -I scripts/10_score_phase3.py out/phase3 out/pilot
```
**Summary CSVs:** `out/phase3/stage3_stability.csv`, `out/phase3/stage5_dose.csv`, `out/phase3/stage6_decoys.csv`, `out/phase3/phase3b_synergy.csv` (`204` raw `.json`/`.npz` pairs under `out/phase3/raw/`).

### 3.1 Stage 3 — Stochastic Rank Stability (`20` draws, `temp=0.7`, `cell_idx=0`, `Unknown`) — **PASS**

Pre-registered Amendment 3 bars: `RBO >= 0.30` and `residual_r >= 0.40`.

| Compound (`5.0 uM`, `Unknown`) | Draws ($n$) | Mean Genes | Mean `RBO@200` | `Jaccard@200` | Mean `residual_r` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Resveratrol** *(in-training)* | 20 | 860.8 | **0.584** | 0.515 | **0.833** | **PASS** |
| **Quercetin** *(absent)* | 20 | 642.5 | **0.489** | 0.563 | **0.761** | **PASS** |
| **Sulforaphane** *(absent, extreme OOD)* | 20 | 868.2 | **0.623** | 0.614 | **0.839** | **PASS** |

### 3.2 Stage 5 — Dose Sensitivity (`0.01, 0.05, 0.5, 5.0 uM`, `K=4` cells, `Unknown`) — **PASS on 4/5 (Quercetin non-monotonic)**

`0.01–0.5 uM` from `out/phase3/raw/`; `5.0 uM` reused from `out/pilot/raw/`.

| Compound | `||res||_2` (`0.01 -> 0.05 -> 0.5 -> 5.0 uM`) | Top-100 `|res|` (`0.01 -> 0.05 -> 0.5 -> 5.0`) | `r(0.05, 5.0)` | `r(0.01, 5.0)` | Monotonic (`5 > 0.05`)? |
|---|---|---|---:|---:|---|
| **Retinoic acid** | `1.354 -> 1.378 -> 1.579 -> 1.771` | `0.1197 -> 0.1219 -> 0.1404 -> 0.1463` | +0.147 | +0.190 | **True** |
| **Resveratrol** | `1.231 -> 1.249 -> 1.706 -> 2.055` | `0.1087 -> 0.1100 -> 0.1504 -> 0.1648` | +0.396 | +0.391 | **True** |
| **Quercetin** | `2.086 -> 2.081 -> 2.470 -> 1.734` | `0.1641 -> 0.1644 -> 0.1923 -> 0.1480` | +0.439 | +0.438 | **False** *(peaks at 0.5 uM)* |
| **Sulforaphane** | `1.329 -> 1.285 -> 1.308 -> 1.788` | `0.1199 -> 0.1164 -> 0.1167 -> 0.1511` | +0.386 | +0.410 | **True** |
| **Trametinib** | `1.860 -> 1.757 -> 2.105 -> 2.281` | `0.1501 -> 0.1414 -> 0.1657 -> 0.1745` | +0.657 | +0.641 | **True** |

**Key takeaway:** Compared against Stage 3's within-dose noise floor (`r = 0.761–0.839`), changing `Concentration:` from `0.05` to `5.0 uM` genuinely shifts both magnitude and gene rank (`r = 0.147–0.657`), with `0.01` and `0.05 uM` flat/near-baseline and step-ups between `0.05 -> 0.5 -> 5.0 uM` (matching Tahoe's trained grid; Quercetin uniquely peaks at `0.5 uM` rather than `5.0 uM`).

### 3.3 Stage 6 — Decoy Null (`3` absent nutraceuticals vs `20` absent decoys, `Unknown`, `K=3`) — **FAIL (NRF2 enrichment)**

| Group (`Unknown`, `5.0 uM`, `K=3`) | `||res||_2` | Mean NRF2 residual | Mean NRF2 in top-200 `+` | `r` vs Sulforaphane | `r` vs Quercetin |
|---|---:|---:|---:|---:|---:|
| **Quercetin** | 1.753 | -0.0457 | 0.00 / 12 | -0.045 | +1.000 |
| **EGCG** | 1.599 | -0.0559 | 0.00 / 12 | +0.101 | +0.703 |
| **Sulforaphane** | 1.687 | -0.0143 | 0.33 / 12 | +1.000 | -0.045 |
| **20 Absent Decoys** *(mean / range)* | — | **-0.0236** (`-0.0505..+0.0184`) | **0.32 / 12** | **+0.266** *(max +0.678)* | **+0.303** *(max +0.789)* |

- **Pre-registered Mann-Whitney test (`Nutra > Decoys`):** `mean_NRF2_res` $U = 15.0$, **$p = 0.9145$**; `top200_hits` $U = 21.5$, **$p = 0.8009$** -> **FAIL** on the NRF2 decoy bar (consistent with A549's `KEAP1`-mutant constitutive NRF2 state and CellGemma's zero output on inducible detox genes).
- **Important positive nuance (distinctiveness):** The 20 decoys do **not** collapse onto a single generic vector (`mean r vs Quercetin = +0.303`, `mean r vs Sulforaphane = +0.266`).

### 3.4 Phase 3B (Exploratory) — Combinatorial Synergy & Prompt-Order Audit (`Unknown`, `5+5 uM`, `K=3`)

| Pair (`A + B`, `5+5 uM`) | Order Invariance `r(A+B, B+A)` / `RBO` | Norm `A` / `B` / `A+B` / `Add` | `r(A+B, A)` / `r(A+B, B)` | `r(A+B, A+B add)` | Non-additive $1 - R^2$ |
|---|---:|---|---:|---:|---:|
| **Panobinostat + Trametinib** *(positive ctrl)* | **+0.844** / 0.515 | `2.31 / 2.28 / 2.30 / 3.64` | `+0.493 / +0.719` | +0.764 | 0.417 |
| **Quercetin + Sulforaphane** | **+0.390** / 0.252 | `1.75 / 1.69 / 1.38 / 2.38` | `+0.601 / +0.400` | +0.728 | 0.471 |
| **Quercetin + EGCG** | **+0.918** / 0.557 | `1.75 / 1.60 / 1.71 / 3.09` | `+0.903 / +0.816` | **+0.934** | **0.128** |
| **Resveratrol + Quercetin** | **+0.449** / 0.296 | `2.07 / 1.75 / 1.46 / 2.63` | `+0.615 / +0.371` | +0.731 | 0.466 |

- **Top non-additive (`res_comb - (res_A + res_B)`) shifts:**
  - `Panobinostat + Trametinib`: `+` `IGFBP3(+0.33), MDM2(+0.32), CA12(+0.28), GRB10(+0.28), FMNL2(+0.27)` | `-` `SPAG9(-0.23), GALNT2(-0.20), LRPPRC(-0.19)`
  - `Quercetin + Sulforaphane`: `+` `MT-CO3(+0.21), SLC6A6(+0.20), PAPPA(+0.18)` | `-` `NRIP1(-0.24), VIM(-0.24), MCL1(-0.24)`
  - `Quercetin + EGCG`: `+` `FTL(+0.26), MT-CO1(+0.26), MT-CO3(+0.25)` | `-` `YEATS2(-0.25), MCL1(-0.24), SPTBN1(-0.22)`
  - `Resveratrol + Quercetin`: `+` `IGFBP4(+0.22), ARHGAP5(+0.22), EHBP1(+0.22)` | `-` `SMAD3(-0.26), SPTBN1(-0.26), MET(-0.24)`
- **Key methodological findings for combination screens:**
  1. **Sub-additive amplitude scaling:** The `ExpressionDecoder` / residual output never doubles in norm (`A+B` norm stays `1.38–2.30`, equal to or smaller than a single drug, vs `2.38–3.64` for linear addition).
  2. **Prompt-order bias is pair-dependent:** Similar polyphenols (`Quercetin + EGCG`, `r = +0.918`) and strong training drugs (`Panobinostat + Trametinib`, `r = +0.844`) are order-invariant, whereas structurally unrelated nutraceutical pairs (`Quercetin + Sulforaphane`, `r = +0.390`; `Resveratrol + Quercetin`, `r = +0.449`) show substantial prompt-order sensitivity—meaning **averaging both `A+B` and `B+A` orders is mandatory** for any future 2-way combination screen, and 3-way/4-way stacking should not be trusted without order-permutation controls.

---

## Stage 8 — External GEO Validation (`out/geo/`, 7 Series / 21 Contrasts, Zero GPU)

**Lock & Execution:** Pre-registered screening (`scripts/12_screen_geo.py` -> `out/geo/geo_candidates.csv`, `36` hits) followed by **Amendment 5** in `PREREGISTRATION.md` (locked `2026-12-03` after inspecting `GSE241672` sample metadata and *before* downloading any expression matrices).
```bash
python -I scripts/12_screen_geo.py out/geo
python -I scripts/13_run_stage8_geo.py data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json out/geo
```
**Outputs:** `out/geo/stage8_external_validation.csv` and `out/geo/stage8_pathway_geo_vs_cg.csv`.
**Uniform Scoring Metric:** Library-size CPM on raw count matrices filtered to expressed genes (`mean_ctrl_CPM >= 1.0`) intersected with CellGemma's `19,720`-gene universe (`11,372–12,205` genes scored per contrast via `log2((mean_tr_CPM + 1) / (mean_ctrl_CPM + 1))`; `GSE351741` CPM sign checked against `DESeq2` `Control vs Quercetin (Q)` `log2FoldChange`: `r = +0.969`, `n = 12,196`).

### 8.1 Genome-Wide External Correlation vs. Dataset Mean-Shift Baseline

| GEO Series | Compound (GEO Dose) | Cell Line (`n` ctrl/tr) | Matched CG (`Unknown`) | Genes (`N`) | `r` (`pred_lfc`) | `rho` (`pred_lfc`) | `r` (`residual`) | `r` (`mean_delta`) | $\Delta r$ (`pred - md`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `GSE351741` | Quercetin (`0.1 uM`) | `HCE` (`2/2`) | `Quercetin @ 0.05 uM` | 12,198 | +0.035 | +0.065 | +0.028 | +0.027 | +0.008 |
| `GSE282022` | Quercetin (`50 uM`) | `HCCLM3` (`3/3`) | `Quercetin @ 5 uM` | 11,698 | -0.049 | -0.036 | -0.055 | -0.012 | -0.037 |
| `GSE305867` | EGCG (`40 uM`) | `MDA686TU` (`6/6`) | `EGCG @ 5 uM` | 11,838 | -0.002 | -0.033 | +0.005 | -0.012 | +0.009 |
| `GSE305867` | Resveratrol *(bonus, `15 uM`)* | `MDA686TU` (`6/6`) | `Resveratrol @ 5 uM` | 11,838 | -0.055 | -0.010 | -0.060 | -0.024 | -0.031 |
| `GSE256433` | EGCG (`40 uM`) | `MM.1S` (`3/3`) | `EGCG @ 5 uM` | 11,372 | -0.000 | +0.042 | -0.015 | +0.025 | -0.025 |
| `GSE301803` | EGCG *(primary EpSCs, `2 uM`)* | `EpSCs` (`3/3`) | `EGCG @ 5 uM` | 12,205 | -0.012 | -0.013 | -0.012 | +0.002 | -0.014 |
| `GSE280446` | Sulforaphane (`1 uM`) | `MDA-MB-231` (`3/3`) | `Sulforaphane @ 0.5 uM` | 11,819 | -0.011 | +0.020 | -0.009 | -0.003 | -0.008 |
| `GSE241672` | Sulforaphane (`0.01–10 uM`, 7 doses) | **`A549`** *(exact line, `4/4`)* | `Sulforaphane @ 0.01–5 uM` | 12,194 | `-0.020..+0.063` | `+0.002..+0.074` | `-0.026..+0.036` | `+0.001..+0.075` | **`-0.028..-0.006`** *(7/7 < 0)* |
| `GSE241672` | Sulforaphane (`0.01–10 uM`, 7 doses) | **`MCF7`** *(`KEAP1`-wt, `4/4`)* | `Sulforaphane @ 0.01–5 uM` | 12,034 | `+0.041..+0.070` | `+0.028..+0.126` | `+0.018..+0.049` | `+0.040..+0.102` | `-0.032..+0.009` |

- **External generalization fails completely:** Across all `21` external RNA-seq contrasts (`7` GEO series), CellGemma's pure compound `residual_vec` shows near-zero correlation (`r = -0.060` to `+0.049`). In `17 of 21` contrasts (and **7 of 7** exact cell-line-matched **A549** `GSE241672` Sulforaphane doses), adding CellGemma's predicted residual performs *worse* than the static `mean_delta_global` baseline ($\Delta r < 0$).
- By comparison, real-world cross-line concordance in `GSE241672` (`10 uM` Sulforaphane, **A549 vs. MCF7**) is $r = +0.316$ ($\rho = +0.353$, $N = 11,140$), showing that substantial real biological reproducibility exists across RNA-seq labs and even cell lines—CellGemma simply does not capture it for absent/OOD nutraceuticals.

### 8.2 KEAP1 / NRF2 Biological Reality Check (`GSE241672` A549 vs. MCF7)

`GSE241672` directly resolves Stage 6's open question about why CellGemma predicted zero NRF2 induction for Sulforaphane in A549:

| Pathway Panel | `GSE241672` Sulforaphane Dose (`uM`) | GEO **A549** (`KEAP1`-mut) Mean `log2FC` | GEO **MCF7** (`KEAP1`-wt) Mean `log2FC` | CellGemma A549 `Unknown` Mean `res` / `pred` |
|---|---:|---:|---:|---:|
| **`NRF2_12`** | `0.01 uM` | +0.015 | +0.065 | `-0.011 / -0.004` |
| **`NRF2_12`** | `0.0316 uM` | +0.011 | +0.113 | `-0.010 / -0.004` |
| **`NRF2_12`** | `0.1 uM` | -0.035 | +0.243 | `-0.010 / -0.004` |
| **`NRF2_12`** | `0.316 uM` | -0.018 | **+0.481** | `-0.031 / -0.025` |
| **`NRF2_12`** | `1.0 uM` | +0.023 | **+1.251** | `-0.031 / -0.025` |
| **`NRF2_12`** | `3.16 uM` | -0.018 | **+2.232** | `-0.010 / -0.004` |
| **`NRF2_12`** | `10.0 uM` | +0.144 | **+2.494** | `-0.010 / -0.004` |

At `10 uM` Sulforaphane in `GSE241672`:
- **MCF7 (`KEAP1`-wildtype)** mounts a classic, textbook NRF2 response (`NRF2_12` mean `+2.494` log2FC: `AKR1C1 +4.716`, `SLC7A11 +2.959`, `TXNRD1 +2.307`, `HMOX1 +2.171`, `SRXN1 +1.998`, `GCLM +1.985`, `NQO1 +1.866`), with `AKR1C1/2/3`, `AKR1B10`, `ALDH3A1`, `PTGR1`, `GPX2` dominating the top induced genes from `0.316–10 uM`.
- **A549 (`KEAP1`-mutant)** in the *exact same experiment* is functionally flat across `0.01–3.16 uM` (`-0.035` to `+0.023`) and barely shifts at `10 uM` (`+0.144`: `NQO1 +0.121`, `GCLM -0.190`, `SLC7A11 -0.041`), confirming that constitutive NRF2 activation in A549 genuinely suppresses inducible NRF2 fold-changes in vitro.
- **AhR (`AHR_4`) & Non-A549 Contexts:** Outside A549, GEO still shows strong pathway responses that CellGemma misses entirely (`GSE351741` Quercetin `0.1 uM` HCE `AHR_4 = +1.296` vs CG `+0.000`; `GSE282022` Quercetin `50 uM` HCCLM3 `AHR_4 = -1.902` vs CG `+0.003`; `GSE256433` EGCG `40 uM` MM.1S `NRF2_12 = +0.833` vs CG `-0.049`).

---

## Amendment 6 — MCF7 (`KEAP1`-Wildtype) Follow-Up Check (`out/mcf7/`, 20 GPU Generations)

**Run GPU inference (`rdkit` SMILES, `temperature=0.7`, `max_new_tokens=2048`):**
```bash
python scripts/14_mcf7_sweep.py --prep-controls --geo-dir data/geo --out out/mcf7
python scripts/14_mcf7_sweep.py --run --out out/mcf7
```
**Reproduce scoring locally (Zero GPU):**
```bash
python -I scripts/15_score_mcf7.py out/mcf7 data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json
```
**Outputs:** `out/mcf7/mcf7_controls.json`, `out/mcf7/mcf7_manifest.csv`, `out/mcf7/mcf7_validation_summary.csv`, and `out/mcf7/raw/*.{json,npz}` (`20` pairs, `0` truncated/degenerate generations).

### 6.1 Pathway & Norm Summary (`MCF7` vs. `A549` vs. Real `GSE241672` MCF7 `10 uM`)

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

- **Per-gene `NRF2_12` breakdown (`MCF7_SFN_Unknown_5uM` & `MCF7_SFN_Named_5uM`):** `10/12` NRF2 targets emit literally `0.0000` residual (`Unknown`: `HMOX1 = +0.0009`, `AKR1B10 = +0.0012`, all others `0.0000`; `Named`: `NQO1 = -0.0448`, `SLC7A11 = -0.0047`, all others `0.0000`), compared with `+1.667` (`FTH1`) to `+4.773` (`AKR1B10`) in measured `GSE241672` MCF7 `10 uM`.

### 6.2 External Validation vs. `GSE241672` Sulforaphane RNA-seq (`out/mcf7/mcf7_validation_summary.csv`)

| Condition | GEO Line | Dose (`uM`) | Genes (`N`) | `r` (`pred_lfc`) | `rho` (`pred_lfc`) | `r` (`residual`) | `r` (`mean_delta`) | $\Delta r$ (`pred - md`) | `NRF2_res` (`top200`) |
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

### 6.3 Cell-Line Context Sensitivity & Assay Bridge

| Comparison | Residual Pearson `r` | Residual Spearman `rho` | Interpretation |
|---|---:|---:|---|
| `MCF7_SFN_Unknown_5uM` vs `A549tahoe_SFN_Unknown_5uM` | **+0.019** | +0.019 | `Source:` switches output completely away from A549 |
| `MCF7_SFN_Unknown_5uM` vs `A549bulk_SFN_Unknown_5uM` | **+0.022** | -0.003 | Context shift persists with identical bulk RNA-seq prep |
| `MCF7_SFN_Unknown_0.5uM` vs `A549tahoe_SFN_Unknown_0.5uM` | **-0.000** | +0.000 | Orthogonal across cell lines at `0.5 uM` |
| `MCF7_Quercetin_Unknown_5uM` vs `A549tahoe_Quercetin_Unknown_5uM` | **+0.015** | +0.002 | Same context shift for Quercetin |
| `MCF7_Trametinib_Unknown_5uM` vs `A549tahoe_Trametinib_Unknown_5uM` | **+0.048** | +0.023 | Same context shift even for in-training Trametinib |
| `MCF7_SFN_Unknown_5uM` vs `MCF7_SFN_Named_5uM` | **+0.743** | +0.364 | Name-agnostic consistency holds in MCF7 |
| `A549bulk_SFN_Unknown_5uM` vs `A549tahoe_SFN_Unknown_5uM` *(bridge)* | **+0.442** | +0.137 | Bulk normalization preserves A549 behaviour (`lfc_r=+0.703`) |

- **Verdict:** CellGemma clearly reads the MCF7 `Source:` profile (suppressing luminal markers `TFF1 -0.339`, `GREB1 -0.302`, `AGR2 -0.286`, `KRT18 -0.193`, `GATA3 -0.184` in `MCF7_SFN_Unknown_5uM`, and `KRT8 -0.476`, `TFF1 -0.387`, `KRT19 -0.372` in `MCF7_Trametinib_Unknown_5uM`), yet still predicts zero `NRF2_12` induction and `r_res = -0.029..+0.010` (`9/9` losing to `mean_delta_global`). This definitively eliminates `A549` `KEAP1`-mutant biology as the cause of CellGemma's pathway failure.

---

## Amendment 7 — 70-Compound Substructure Generalization Sweep (`out/panel70/`, 128 New + 6 Pilot GPU Generations)

**Run GPU inference (`rdkit` SMILES, `Drug name: Unknown`, `5.0 uM`, `temperature=0.7`, `max_new_tokens=2048`, `K=2` A549 cells):**
```bash
python scripts/16_panel70_sweep.py --panel out/exploratory_nutraceutical_panel.csv --pilot-dir out/pilot --out out/panel70
```
**Reproduce scoring locally (Zero GPU):**
```bash
python -I scripts/17_score_panel70.py out/exploratory_nutraceutical_panel.csv out/panel70 out/pilot
```
**Outputs:** `out/panel70/panel70_manifest.csv`, `out/panel70/panel70_summary.csv`, `out/panel70/panel70_class_summary.csv`, and `out/panel70/raw/*.{json,npz}` (`128` pairs for `64` new compounds; `0/128` degenerate generations; `cell00` vs `cell01` replicate `residual_r` mean `+0.543`, range `+0.243..+0.757`).

- **Global Mantel Correlation (`2,415` compound pairs: Morgan Tanimoto vs. CellGemma `residual_r`):** **Pearson `r = +0.2555`**, **Spearman `rho = +0.2151`** (pairwise `residual_r` mean `+0.2854`, std `0.2743`, range `-0.224..+0.927`).
- **Tahoe Resemblance (`max_tanimoto`) vs. Residual Metrics (`n = 70`):** `||res||_2` `r = -0.105` (`rho = -0.109`); `NRF2_12` **`r = -0.316` (`rho = -0.470`)**; `AHR_4` `r = +0.058` (`rho = +0.026`); `RAR_7` `r = -0.043` (`rho = +0.032`).

### 7.1 Tahoe Resemblance Bin Breakdown (`out/panel70/panel70_class_summary.csv`)

| Tahoe Resemblance Bin | Compounds (`n`) | Mean `max_tan` | Mean `||res||_2` | Within-Bin Pair `r` | `NRF2_12` Mean `res` | `AHR_4` Mean `res` | `RAR_7` Mean `res` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bin1_extreme_OOD_<0.20` | 16 | 0.106 | 2.020 | +0.400 | -0.0277 | -0.0005 | +0.0000 |
| `Bin2_mid_OOD_0.20_0.45` | 41 | 0.294 | 1.955 | +0.296 | -0.0388 | -0.0004 | +0.0002 |
| `Bin3_Tahoe_adj_>=0.45` | 10 | 0.600 | 1.863 | +0.452 | -0.0461 | +0.0012 | -0.0001 |
| `Bin4_in_Tahoe_1.0` | 3 | 1.000 | 1.978 | +0.202 | -0.0348 | -0.0020 | +0.0002 |

### 7.2 Chemical Class Coherence & Pathway Audit (`out/panel70/panel70_class_summary.csv`)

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

- **Universal pathway blindness (`70/70`):** `69/70` compounds have `nrf2_mean_res <= 0` (max `+0.01035` `Ajoene`; max `nrf2_top200_mean = 1.0/12` `Hydroxytyrosol`), `AHR_4` peaks at `+0.01202` (`Apigenin`, max `0.5/4` top-200), and `RAR_7` peaks at `+0.00905` (`Ellagic acid`, max `0.5/7` top-200). Closer chemical similarity to Tahoe training compounds makes `NRF2_12` *more* negative (`r = -0.316`, `rho = -0.470`), not positive.

### 7.3 Allium 17-Compound Sulfur SAR Ladder & Structural Attractor Flips

- **Allium 17-compound ladder:** Within-subclass `r = +0.394` (`41` pairs) vs. between-subclass `r = +0.375` (`95` pairs) — inert precursors (`Cysteine Sulfoxides`), reactive `Thiosulfinates`, and `Downstream Sulfides` show virtually no subclass separation (`between r = +0.319..+0.399`) and correlate broadly with `Sulforaphane` (`mean r = +0.423`, `+0.475`, `+0.560` respectively).
- **Attractor jumps among close analogs (`out/panel70/panel70_summary.csv`):** Although polyphenol scaffolds cluster tightly (`Kaempferol` ↔ `Apigenin` `r = +0.927`, `Quercetin` ↔ `Fisetin` `+0.883`, `Cyanidin` ↔ `Delphinidin` `+0.878`), small modifications frequently flip predictions between two near-orthogonal modes (`SMAD3/NRIP1/MSN` up vs. `VIM/MT2A/RPS6` up): `Pterostilbene` (`max_tan = 0.630` to `Resveratrol`) gives `r = -0.035` vs. `Resveratrol` (`+0.675` vs. `Quercetin`); `Beta-Carotene` (`0.800` to `Retinoic acid`) gives `r = +0.135` vs. `Retinoic acid` (`+0.639` vs. `Sulforaphane`); and `PEITC` (`r_vs_SFN = -0.009`, `r_vs_Quercetin = +0.704`) splits from the other 7 `Cruciferous ITCs & Indoles` (`r_vs_SFN = +0.408..+0.624`).

---

## Overall Audit Synthesis & Next Options

1. **Final Audit Verdict:** CellGemma (`google/cellgemma-e4b`) passes *internal SMILES-sensitivity and stability* checks in Tahoe-100M A549 (RDKit SMILES sensitivity, Stage 4 swap margin `+0.641`, Stage 3 stability `RBO = 0.489–0.623`, Stage 5 dose modulation, warhead ablation `Sulforaphane -> Methylsulfinylbutane` `+0.640 -> +0.225`, global 70-compound Mantel `r = +0.2555`, and `Source:` cell-line conditioning in MCF7), **but fails biological mechanism recovery and external RNA-seq generalization across every test** (`Retinoic acid` RAR residuals `= 0.000`, Stage 6 decoy NRF2 test `p = 0.915`, Stage 8 GEO external correlation `r_residual = -0.060..+0.049` with `delta_r < 0` on `17/21` contrasts, Amendment 6 `KEAP1`-wildtype MCF7 `NRF2_res = +0.0002` and `delta_r < 0` on `9/9` contrasts vs. `GSE241672`, and `0/70` compounds activating `NRF2_12`, `AHR_4`, or `RAR_7`).
2. **Publication / Archive Ready:** All raw artifacts (`out/pilot/`, `out/phase3/`, `out/geo/`, `out/mcf7/`, `out/panel70/`), pre-registration (`PREREGISTRATION.md`, Amendments 1–7), living results (`RESULTS.md`), and scripts (`01`–`17`) are complete and ready for GitHub / Zenodo release.
