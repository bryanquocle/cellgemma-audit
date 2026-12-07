# CellGemma Study - session notes

## Dec 1, 2026 - Stages 0 and 1 COMPLETE

Env: isolated venv at .venv (python 3.9.7, rdkit 2025.09.2, duckdb 1.4.5, pyarrow 21.0.0). Anaconda base left untouched. Run scripts as ./.venv/Scripts/python.exe -I scripts/<f>.py
Note: conda run -n base fails on multi-line -c scripts. Always write to a file.

### Findings
- Tahoe-100M used ONLY 3 doses: 0.05, 0.5, 5.0 uM (+28 vehicle at 0.0). Parsed all 1344 sample_metadata rows.
- Tahoe SMILES == PubChem ConnectivitySMILES exactly (verified on resveratrol + retinoic acid). Use ConnectivitySMILES in all prompts.
- Within-Tahoe nearest-neighbour Tanimoto median = 0.307. That is the yardstick.
- Quercetin 0.462 (pctile 69, nearest = Rutin, its own glycoside); EGCG 0.283 (pctile 43, nearest = gallic acid); Sulforaphane 0.146 (pctile 1, nothing like it).
- CONFOUND to report: Tahoe has flavonoid GLYCOSIDES (rutin, baicalin, daidzin, hesperidin), not the aglycones. Glycosides are the less bioactive forms.
- GEO automated search is NOT usable; hits are mostly incidental mentions. Manual screening rule is pre-registered.

#

---

## Dec 2, 2026 — both blockers cleared without Bryan logging in

Bryan asked whether to sign into Hugging Face. He does not need to. Neither
blocker from Dec 1 survived.

**The Space question, answered by reading its source instead of its UI.**
`https://huggingface.co/api/spaces/google/cellgemma` lists its files; `app.py`,
`engine.py` and `requirements.txt` were downloaded to the scratchpad. The Space
is gradio on `zero-a10g` (free ZeroGPU), status RUNNING. `PredictRequest` takes
`drug_name` and `smiles` as separate free-text fields, and
`engine.prepare_cell_and_prompt` writes them into the prompt verbatim as
`Drug name:` / `Drug SMILES:` / `Concentration: N uM`. Stage 4 is therefore
runnable. Lesson worth keeping: a Space's input schema is public, so never wait
on a human to describe a UI that can be read from source.

Caps found in the Space: `max_new_tokens` 32-1024 (model card default is 8192),
`temperature` 0.0-1.5 (so deterministic runs are possible), `cell_idx` 0-99,
`concentration_um` 0.001-100, `dataset` tahoe or k562. It rate-limits and uses a
CSRF token, and it is free shared hardware, so it gets a handful of hand-checked
prompts, not the few thousand generations the study needs.

**The token is unnecessary.** The datasets-server `/filter` endpoint answers
anonymously:

    curl -sG https://datasets-server.huggingface.co/filter       --data-urlencode "dataset=tahoebio/Tahoe-100M"       --data-urlencode "config=pseudobulk_differential_expression"       --data-urlencode "split=train"       --data-urlencode "where=\"drug\"='Resveratrol' AND \"Cell_Name_Vevo\"='A549' AND \"concentration\"=5.0"       --data-urlencode "limit=100"

Verified counts: resveratrol 501,680 rows; A549 at 0.05 uM 62,710; A549 at
5.0 uM 125,420. 62,710 = the full Ensembl gene set, so those are exactly one and
two complete replicates. `scripts/04_locate_drug_files.py` (the parquet footer
binary search that hit HTTP 429) is **abandoned** — keep the file for the record,
do not run it.

**The two findings that actually matter, both now in PREREGISTRATION.md
Amendment 1 (dated Dec 2, written before any inference):**

1. **The SMILES convention is unresolved.** The Space re-canonicalises with
   RDKit rather than passing the string through, and that changes the text for
   4 of our 5 compounds (resveratrol `C1=CC(=CC=C1...` becomes
   `Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1`; only sulforaphane is unchanged). The earlier
   "verified not assumed" claim in the pre-registration is now superseded: both
   Tahoe's Kekule form and the RDKit aromatic form are live candidates for what
   the model trained on. Stage 2 runs the retinoic acid round-trip under both
   forms and lets the data pick.
2. **The DESeq2 table carries its own noise floor.** A549 resveratrol at 5.0 uM
   was run on two independent plates (6 and 14). NQO1 reads -0.213 (padj 0.069)
   on one and -0.039 (padj 0.92) on the other. Plate-to-plate Pearson is the
   ceiling any model could hit, and the pre-registered 0.40 bar was set without
   knowing it. The bar stays at 0.40; the ceiling now gets computed and reported
   next to it. If the ceiling is at or under 0.40, the study stops at Stage 2 and
   that is the finding.

## RESUME HERE

1. Write `scripts/05_pull_ground_truth.py`: page the `/filter` endpoint
   (limit=100, offset stepping, polite backoff) for retinoic acid and
   resveratrol, A549, all three doses, all plates. Write tidy CSVs to
   `out/ground_truth/`. Expect ~630 requests per full condition, so cache and
   make it resumable.
2. Compute the plate-to-plate Pearson ceiling for every two-plate condition.
   This is a free, no-GPU result and it decides whether Stage 2 is gradeable at
   all. Do this before any inference.
3. Only then run the Stage 2 round-trip, twice, once per SMILES form. Needs a
   GPU; the Space is not the place for it.

---

## Dec 2, 2026 (afternoon) — noise ceiling RESULT, and a provenance flag

### Provenance flag, recorded first because it affects how the result reads

`PREREGISTRATION.md` gained an **Amendment 3** (file mtime 12:13) and
`scripts/06_noise_ceiling.py` was rewritten (12:14) by something other than the
session that wrote Amendments 1 and 2. Amendment 3's own text cites "an
independent adversarial audit of the pre-registration", which matches the
Gemini review Bryan was running at that time. It has not been confirmed who
applied it.

**Timing, stated plainly:** four of the eight ground-truth CSVs (all four
Resveratrol slices) were already on disk at 11:37-11:42. Amendment 3 was written
at 12:13. It asserts it was written "before analyzing ground-truth numbers",
which can be true — files on disk are not an analysis — but it is a weaker
position than Amendment 2, which was written while the pull was still running.

**The part that needs Bryan's judgement:** Amendment 3 replaces the Stage 2 stop
rule (`A <= 0.40`) with an attenuation-corrected one (`A <= 0.16` single plate,
`A <= 0.09` two-plate mean). Under the original rule the study stops. Under the
new rule it continues. The attenuation correction is legitimate statistics
(a noise-free model can only reach `sqrt(A)` against one noisy plate), but the
amendment that loosens the stop rule arrived after data landed, which is exactly
the pattern pre-registration exists to catch. Both verdicts are therefore kept
in the record below; Amendment 3 does not silently overwrite Amendment 2.

### The numbers (A549, CellGemma's 19,720 decoder genes, baseMean >= 10)

| Test | What it measures | Pearson |
|---|---|---|
| A replicate | same drug, plate 6 vs 14 | **0.385** |
| B_same | different drugs, same plate | **0.442** |
| B_cross | different drugs, different plates | 0.342 |
| C | (Resv - RA) reproducibility across plates | **0.077** |
| mean_delta_global | constant vector, ignores the compound | **0.366** |

All three Amendment 2 stop conditions trip: `B >= A` (0.442 > 0.385),
`A <= 0.40`, `C <= 0.10`. The Amendment 3 attenuation rules do not trip.

**The single most important number:** CellGemma's own constant
`mean_delta_global` scores **0.366** against the A549 resveratrol two-plate
average, while the same drug on a different plate scores **0.385**. A prediction
that does not know which compound was asked about performs about as well as a
real replicate. Genome-wide Pearson on this data cannot distinguish a model that
understands a compound from one that outputs a constant. This vindicates
Amendment 3's point 3 and is a real flaw in the original design, which set a
0.40 bar that the trivial baseline nearly clears.

On all non-null decoder genes (no expression filter) everything collapses:
A = 0.092, C = 0.007. The signal lives entirely in expressed genes.

### The data is not garbage, and that matters

The pre-specified RAR battery under retinoic acid in A549, both plates:
RARB +1.384 / +0.880 (padj 0 / 5.6e-10), CYP26B1 +1.606 / +1.310,
DHRS3 +0.427 / +0.423, STRA6 +0.915 / +0.363. Strong, correct-direction and
reproducible. CYP26A1, HOXA1 and RBP1 are too low-expressed to read (baseMean
0.2 to 7.7).

So real drug-specific biology is present and reproducible. It is concentrated in
a handful of pathway genes and is drowned when correlated across ~10,000 genes.
The honest conclusion is **not** "the measurement is too noisy to grade a model"
but "genome-wide Pearson is the wrong metric, and the benchmark's own headline
metric is largely measuring a shared floor."

## RESUME HERE

1. **Bryan confirms the provenance of Amendment 3** and decides whether it
   stands, is revised, or is withdrawn. Nothing downstream should run until that
   is settled, because it sets the Stage 2 pass bar.
2. If it stands: Stage 2 as Amendment 3 defines it — score the pure LLM residual
   separately from total predicted_lfc, and require beating `mean_delta_global`,
   not just clearing 0.40. This needs a GPU.
3. Targeted pathway scoring (does the model move RARB, CYP26B1, DHRS3, STRA6 for
   retinoic acid?) is a better Stage 2 than any genome-wide correlation, and the
   ground truth for it is already downloaded and verified.

---

## Dec 2 (evening) – Dec 3, 2026 — Phase 2 Pilot COMPLETE, Gate 2 PASS, Phase 3 prepped

**Provenance resolution:** Bryan reviewed and explicitly approved Amendment 3 (12:12), authorized pulling the three orthogonal high-SNR A549 controls (`Panobinostat` p12, `Trametinib` p3+p12, `Bortezomib` p3 via `scripts/05b_pull_pilot_controls.py`), and rented an RTX 4090 pod for Phase 2.

### Phase 2 Key Outcomes (`out/pilot/`, 220 generations, `temperature=0.7`, `max_new_tokens=2048`, `K=5` A549 cells)
*(Note: greedy `temperature=0.0` entered an 8,192-token repetition loop on `Resveratrol_rdkit` cell 01 and was replaced cleanly with `temperature=0.7` before any scoring.)*

1. **SMILES format settled (`Drug name: Unknown`):** RDKit canonical aromatic SMILES won decisively over Tahoe Kekule SMILES (mean `residual_r = +0.303` vs `+0.158`; Kekule collapsed Resveratrol to `-0.026`).
2. **Stage 2 round-trip:** CellGemma beat `mean_delta_global` clearly on `Trametinib` (`residual_r=+0.369`), `Bortezomib` (`+0.346`), and `Panobinostat` (`+0.243`), tied total on `Resveratrol` (`residual_r=+0.251`), and had near-zero genome-wide residual on `Retinoic acid` (`+0.044`).
3. **Stage 4 Headline Test (Gate 2) — PASS:** `mean_swap_margin = +0.641` (bar `>= +0.10`), `mean_unknown_r = +0.913` (bar `>= +0.40`). CellGemma follows chemical SMILES over swapped compound names on both seen drugs and absent nutraceuticals.
4. **Chemistry Triad & Pathway Deep-Dive (`scripts/08b_pilot_deepdive.py`):**
   - Deleting `-N=C=S` drops correlation with `Sulforaphane (Unknown)` from `+0.640` (`Iberin`) to `+0.225` (`Methylsulfinylbutane`) -> genuine sensitivity to the electrophilic warhead.
   - **Targeted RAR check (answering item 3 above):** `Retinoic acid` emitted `res = +0.0000` (`0/5` top-200 hits) on all 7 RAR genes (`RARB`, `CYP26B1`, `DHRS3`, `STRA6`), and `Quercetin`/`Sulforaphane` emitted `+0.0000` on inducible `AhR`/`NRF2` targets (`CYP1A1`, `NQO1`, `HMOX1`), focusing instead on abundant ribosomal/mitochondrial/cytoskeletal genes.

### Phase 3 Prep COMPLETE (Zero GPU)
- Created `RESULTS.md` as the reproducible living report.
- Appended **Amendment 4** to `PREREGISTRATION.md` locking RDKit SMILES, 20 verified absent decoys (`0/20` Tahoe overlap), Stage 3/5/6, and Exploratory Phase 3B (combinatorial synergy + prompt-order audit).
- Built and dry-run verified `scripts/09_phase3_sweep.py` (204 generations) and `scripts/10_score_phase3.py`.

## RESUME HERE
1. Run `scripts/09_phase3_sweep.py --module all --out out/phase3` on RTX 4090 pod (204 generations, ~5.5–6.5 hr, ~\$3.50–\$4.25).
2. Unpack `phase3_out.tar.gz` locally and run `python -I scripts/10_score_phase3.py out/phase3 out/pilot`.
3. Update `RESULTS.md` with Phase 3 + 3B tables and proceed to Stage 8 (GEO external validation, zero GPU).

---

## Dec 3, 2026 (afternoon) — Phase 3 + Exploratory Phase 3B COMPLETE & SCORED

Unpacked `phase3_out.tar.gz` (204/204 files in `out/phase3/raw/`) and ran `scripts/10_score_phase3.py`. Full tables recorded in `RESULTS.md`.

### Key Outcomes
1. **Stage 3 (Stochastic Stability) — PASS:** `Resveratrol` (`RBO=0.584`, `res_r=0.833`), `Quercetin` (`RBO=0.489`, `res_r=0.761`), `Sulforaphane` (`RBO=0.623`, `res_r=0.839`).
2. **Stage 5 (Dose Sweep `0.01 -> 0.05 -> 0.5 -> 5.0 uM`) — PASS on 4/5:** `Retinoic acid`, `Resveratrol`, `Sulforaphane`, and `Trametinib` increase monotonically in residual norm from `0.05` to `5.0 uM` and shift beyond within-dose noise (`r(0.05,5)=0.147–0.657`), whereas `Quercetin` peaks at `0.5 uM` (`2.470` vs `1.734` at `5.0 uM`).
3. **Stage 6 (Decoy Null, `3` nutraceuticals vs `20` absent decoys) — FAIL on NRF2:** Mann-Whitney `p=0.9145` (mean NRF2 residual) / `p=0.8009` (top-200 hits), confirming CellGemma does not emit inducible NRF2 targets in KEAP1-mutant A549. However, decoys do not collapse to a single prior (`mean r=0.266–0.303`).
4. **Phase 3B (Exploratory Synergy):** `Panobinostat+Trametinib` (`order_r=+0.844`) and `Quercetin+EGCG` (`+0.918`) are order-invariant, while `Quercetin+Sulforaphane` (`+0.390`) and `Resveratrol+Quercetin` (`+0.449`) show strong prompt-order sensitivity; all 4 pairs are sub-additive in L2 norm (`1.38–2.30`).
5. **Exploratory 70-compound panel built (`scripts/11_build_nutraceutical_panel.py`):** `out/exploratory_nutraceutical_panel.csv` (`70/70` RDKit-validated, 0 overlaps/duplicates, including 17-compound Allium organosulfur ladder).

## RESUME HERE
1. **Single-Session GPU Pod Runbook (`148` total generations, ~3.8–4.5 hr on RTX 4090, ~\$2.50–\$3.00):**
   - **Amendment 6 (`14_mcf7_sweep.py`, `20` gens):** MCF7 (`KEAP1`-wt) + A549bulk (`GSE241672`) controls (`out/mcf7/mcf7_controls.json`, 1.22 MB).
   - **Amendment 7 (`16_panel70_sweep.py`, `128` gens):** `64` new compounds x `K=2` A549 cells (`out/exploratory_nutraceutical_panel.csv`; reuses `6` compounds from `out/pilot/raw/`).
   - Upload `scripts/14_mcf7_sweep.py`, `out/mcf7/mcf7_controls.json`, `scripts/16_panel70_sweep.py`, and `out/exploratory_nutraceutical_panel.csv` to the pod and run both sequentially in `tmux`.
   - Download `mcf7_out.tar.gz` -> `out/mcf7/` and `panel70_out.tar.gz` -> `out/panel70/`, then run locally:
     - `python -I scripts/15_score_mcf7.py out/mcf7 data/geo out/pilot out/phase3 data/cellgemma_assets/mean_delta_global.json`
     - `python -I scripts/17_score_panel70.py out/exploratory_nutraceutical_panel.csv out/panel70 out/pilot`
2. **After Local Scoring:** Update `RESULTS.md` with Amendments 6 & 7 and finalize documentation for GitHub + Zenodo public release.

---

## Dec 3, 2026 (late afternoon) — Stage 8 External GEO Validation COMPLETE (Zero GPU)

1. Inspected `GSE241672` sample metadata first (`GSE241672_metadata_sample_description.txt.gz`) to verify exact qualifying Sulforaphane concentrations inside `0.01–50 uM` (`0.01`, `0.0316`, `0.1`, `0.316`, `1`, `3.16`, `10 uM`, `n=4` each) vs `0 uM` controls in **A549** and **MCF7**.
2. Locked **Amendment 5** in `PREREGISTRATION.md` before downloading any expression tables (`7` GEO series, `21` total contrasts including exploratory `GSE305867` Resveratrol `15 uM` and primary-cell `GSE301803`).
3. Built and ran `scripts/13_run_stage8_geo.py` cleanly using official HGNC Ensembl-to-symbol mapping (`19,801` ENSG mapped to CellGemma's `19,720`-gene universe) and uniform library-size CPM `log2((mean_tr_CPM + 1)/(mean_ctrl_CPM + 1))` on expressed genes (`mean_ctrl_CPM >= 1.0`).
4. **Findings:**
   - **Zero external transcriptome generalization:** Across all `21` GEO contrasts, pure `residual_vec` correlated at `r = -0.060` to `+0.049`, and `predicted_lfc` lost to static `mean_delta_global` (`delta_r < 0`) in `17/21` contrasts—including **7/7** exact cell-line-matched **A549** `GSE241672` Sulforaphane doses (`-0.028` to `-0.006`), whereas real-world A549 vs MCF7 (`10 uM`) correlated at `r = +0.316` (`n = 11,140`).
   - **KEAP1/NRF2 biological resolution (`GSE241672`):** Real MCF7 (`KEAP1`-wt) shows monotonic NRF2 induction from `+0.065` (`0.01 uM`) to **`+2.494`** (`10 uM`, `AKR1C1 +4.716`), whereas A549 (`KEAP1`-mut) in the same plate/series stays near zero across `0.01–3.16 uM` (`-0.035..+0.023`) and reaches only `+0.144` at `10 uM`. CellGemma's zero NRF2 output in Stage 6 reflects A549 biology *in A549*, yet fails to capture true drug-specific transcriptomic shifts both inside A549 (`r_res ≈ 0`) and across independent lines.

---

## Dec 3, 2026 (evening) — Amendments 6 (MCF7) & 7 (Panel70) COMPLETE & SCORED

1. Unpacked `mcf7_out.tar.gz` (`40` raw files in `out/mcf7/raw/`, `mcf7_controls.json` intact) and `panel70_out.tar.gz` (`256` raw files in `out/panel70/raw/`, `0` degenerate generations).
2. Ran both local scoring scripts cleanly (`./.venv/Scripts/python.exe -I`):
   - `scripts/15_score_mcf7.py` -> `out/mcf7/mcf7_validation_summary.csv`
   - `scripts/17_score_panel70.py` -> `out/panel70/panel70_summary.csv` and `out/panel70/panel70_class_summary.csv`
3. **Headline Outcomes:**
   - **Amendment 6 (`MCF7` `KEAP1`-wt):** CellGemma responds strongly to the MCF7 `Source:` profile (`res_r(MCF7, A549) = +0.015..+0.048`, suppressing luminal markers `TFF1/GREB1/AGR2/KRT8/KRT18/GATA3/ESR1`), and `A549bulk` bridges cleanly to `A549tahoe` (`res_r = +0.442`, `lfc_r = +0.703`). Yet `NRF2_12` stays completely flat even in `KEAP1`-wt MCF7 (`Unknown 5 uM` `+0.0002`, `Named 5 uM` `-0.0041`, `0.00/12` top-200 vs. `+2.494` in real `GSE241672`), and external validation fails `9/9` contrasts (`r_res = -0.029..+0.010`, `delta_r < 0` everywhere).
   - **Amendment 7 (`Panel70`):** Across `70` compounds (`2,415` pairs), Morgan Tanimoto correlates with residual similarity at `r = +0.2555` (`rho = +0.2151`), with tight polyphenol class coherence (`Flavonols +0.834`, `Flavanones +0.796`, `Flavones +0.771`, `Curcuminoids & Phenolic Acids +0.691`), but universal pathway blindness (`69/70` `NRF2_res <= 0`; `Corr(max_tan, NRF2) = -0.316`), flat Allium sulfur SAR subclasses (`within +0.394` vs `between +0.375`), and sharp attractor flips on close analogs (`Pterostilbene` vs `Resveratrol` `r = -0.035`, `Beta-Carotene` vs `Retinoic acid` `+0.135`, `PEITC` vs `Sulforaphane` `-0.009`).
4. Updated `RESULTS.md` with Amendment 6 & 7 tables and final synthesis. Study is ready for GitHub / Zenodo public release.
