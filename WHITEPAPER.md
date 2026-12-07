# When an AI Biologist Reads the Molecule but Not the Biology

**What a pre-registered audit of Google's CellGemma means for anyone being sold AI-predicted biology**

Bryan Quoc Le, Ph.D. — Mendocino Food Consulting LLC
December 2026

---

## The pitch, and the problem with checking it

A new class of AI model claims to predict how human cells respond to a molecule, from the molecule's structure alone. "Virtual cell" models are trained on millions of real experiments where a compound was added to cells and the resulting gene activity was measured. The promise is obvious and enormous: screen an ingredient in an afternoon instead of a quarter, before committing to a single bench experiment.

If you are developing a functional ingredient, a supplement, or a novel food, you will be shown these predictions — in a supplier's deck, a startup's data room, or a consultant's report. This paper is about how to check them, and what happened when I did.

I audited `CellGemma`, Google's open virtual-cell model, on five dietary bioactives: sulforaphane (broccoli), quercetin (onions, apples), EGCG (green tea), resveratrol (grapes) and retinoic acid (the active form of vitamin A). I wrote down the pass/fail criteria before running anything, then ran 572 predictions and compared them against both the model's own training data and seven independent published experiments.

**Nothing here is a health claim.** These were cancer cell lines at concentrations far above anything a diet produces, and the compounds were chosen as probes for the model, not as interventions. The subject is the software.

---

## Finding 1: The standard way of checking these models does not work

The intuitive test is to ask how well the prediction correlates with the measured result across all genes. One number, easy to report, and it is what benchmarks lead with.

It cannot distinguish a working model from a broken one.

Inside CellGemma's own files sits a fixed list of numbers describing how cells respond to *being dosed with anything at all* — the average effect of the experiment itself. I scored that constant against a real measured experiment. **It got 0.366.** Two genuine repeats of the identical experiment, run on different plates in the same lab, only agree with each other at 0.386.

A prediction that does not know which compound you asked about scores about as well as a real replicate.

The reason is that most genes in any cell are doing the same handful of things — building ribosomes, running mitochondria, maintaining structure. Those genes dominate the correlation. The genes that actually tell you what your compound did are a small minority, and they get drowned out. When I isolated just the compound-specific part of the signal, it was **0.077**.

**What to do with this:** When someone shows you a correlation figure for an AI biology prediction, ask what a constant scores on the same test. If they have not run that comparison, the figure tells you nothing. This is the single most useful question in this paper.

---

## Finding 2: The model genuinely reads chemistry

This part surprised me, and it is real.

A natural suspicion is that these models are glorified lookup tables — that they recognize "sulforaphane" as a word and recite what the literature says about it. They are not.

I gave the model deliberately mislabeled inputs: the name *sulforaphane* attached to the chemical structure of *quercetin*. The output followed the structure, not the name, consistently across ten such swaps. I deleted the name entirely, replacing it with `Unknown`, and the output barely changed — it matched the properly named version at **0.913**.

Then a sharper test. Sulforaphane's biological activity comes from one reactive chemical group, an isothiocyanate. I compared the model's output for sulforaphane against a close cousin that keeps that group (iberin) and against a modified version with the group removed (methylsulfinylbutane). Similarity dropped from **0.640** to **0.225**. The model noticed the part of the molecule that matters chemically.

It also reads the cell. Change the input from lung cells to breast cells and the prediction changes appropriately, correctly suppressing genes specific to breast tissue.

So this is not keyword matching. The model has a real, structure-shaped understanding of where a molecule sits among other molecules.

---

## Finding 3: It does not know what the molecule does

Here is where it falls apart, and the cleanest demonstration uses a compound the model was definitely trained on.

Retinoic acid is vitamin A's active form. What it does in a cell is textbook: it switches on a specific, well-known set of genes. In the very dataset this model was trained on, those genes light up strongly and reproducibly — `RARB` more than doubles, with a statistical certainty near absolute.

**CellGemma predicts no change in any of them.** Not a weak signal. Exactly zero, in every run, whether or not it was told the compound's name.

Sulforaphane is worse than silent. Its known mechanism is switching on a battery of protective genes. Across 77 predictions, those genes land in the model's **decreased** list 161 times and its increased list 45 times. Counting only the genes that are actually inducible, and setting aside two that are always-on storage proteins, it is 100 decreases against 6 increases. The model does not merely miss the mechanism; it points the wrong way.

I then tested whether this was specific to my chosen compounds by mixing them in with 20 arbitrary molecules the model had never seen. Statistically, **it could not tell them apart** (p = 0.91). Expanding to 70 dietary compounds: not one activated any of the three pathways tested.

I also checked the most reasonable objection — that the lung cell line I used has a mutation that blunts this exact response, so perhaps the model was right and my cells were wrong. I re-ran it in breast cells without that mutation, where the real published response is dramatic. The model still emitted zero.

---

## Finding 4: Against independent labs, it loses to the constant

Training-data comparisons are a friendly test. The real question is whether predictions hold up against experiments from other laboratories.

I collected seven independent published RNA-seq studies, 21 separate comparisons. The model's own contribution correlated with measured reality at between **−0.060 and +0.049** — indistinguishable from noise. The zero-inference constant beat it in **17 of the 21**, including all seven dose levels where the cell line matched exactly.

For scale: two real experiments on *different cell types* still agree at 0.316. Genuine biology survives the trip between labs. The model's contribution does not.

---

## What this adds up to

CellGemma behaves like a very good **router**. It reads a molecule, works out which neighborhood of cellular behavior that molecule belongs to, and returns a plausible average pattern for that neighborhood. It is genuinely sensitive to chemical structure and to cell type. What it does not have is mechanism — the causal link from this molecule to these genes.

That is a real capability and a real limit, and they are easy to confuse, because the model's output looks the same either way. You receive a confident, specific, genome-wide list of gene changes in both cases.

**This is one audit of one model at one point in time.** It does not show that virtual-cell models cannot work, and the field is moving quickly. It shows that this one, today, cannot be used to infer mechanism, and that the usual benchmark would not have told you.

---

## Five questions to ask before you act on an AI biology prediction

1. **What does a constant score on this benchmark?** If the vendor has not compared against a prediction that ignores the compound, the headline correlation is uninterpretable.
2. **Was my compound in the training data?** Performance on seen compounds says little about unseen ones. Ask for the chemical-similarity distance, not a yes/no.
3. **Does it get a known mechanism right?** Pick a compound with textbook, undisputed biology and check those specific genes. This test takes an hour and is the most informative thing you can do.
4. **Has it been checked against labs outside the training set?** In-distribution performance is the easy case.
5. **How much of the transcriptome does it actually address?** The model here named about 4% of genes; the rest silently fell back to the constant. A genome-wide output is not the same as a genome-wide prediction.

---

## Where this is useful anyway

Structure-sensitivity without mechanism is not worthless — it is just a different tool than advertised. Reasonable uses:

- **Grouping and triage.** If the model places your novel compound near a well-studied one, that is a genuine, chemistry-grounded hint about where to look first.
- **Hypothesis generation, clearly labeled.** Something to design a bench experiment around, never something to substantiate a claim.
- **Prioritizing which assay to run.** It can help order a queue. It cannot replace the queue.

Unreasonable uses: substantiating a health or functional claim, replacing a bench experiment, or supporting a regulatory position. The model cannot carry that weight, and the correlation figure that suggests it can is measuring the wrong thing.

---

## Methods and full data

The complete technical paper, pre-registration (written before any inference, with all seven dated amendments including an unfavorable one disclosed in full), every results table, the raw outputs, and the scripts are published together. Every headline number was independently re-derived from the raw files by a script that does not import any of the original analysis code; all 15 that had a published value to check against reproduced exactly. The technical paper also sets out the decoding parameters in full, including a mid-study change of token budget and sampling temperature that the pre-registration recorded at the time, and the truncation cost that this audit measured afterwards.

**Model:** `google/cellgemma-e4b` (Apache 2.0). **Training data:** Tahoe-100M. **External validation:** GSE241672, GSE256433, GSE280446, GSE282022, GSE301803, GSE305867, GSE351741.

---

*Bryan Quoc Le, Ph.D. is a food scientist and chemist, and the author of 150 Food Science Questions Answered. Research use only. No health, dietary or therapeutic claim is made or implied.*
