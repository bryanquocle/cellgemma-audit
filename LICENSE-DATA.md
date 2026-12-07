# Data licensing and provenance

The **code** in this repository (`scripts/`) is MIT licensed; see `LICENSE`.

The **written work** — `TECHNICAL_PAPER.md`, `WHITEPAPER.md`, `PREREGISTRATION.md`,
`RESULTS.md`, `technical-report.pdf` and the figures — is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use it, adapt it, build on
it, including commercially; please credit the author.

## Where the data came from

### Ground truth: Tahoe-100M (`out/ground_truth/*.csv.gz`)

DESeq2 pseudobulk differential-expression tables derived from the **Tahoe-100M**
dataset, released by Tahoe Therapeutics (formerly Vevo Therapeutics) under
**CC0 1.0 Universal** (public domain dedication). CC0 imposes no restriction on
redistributing derived data and requires no attribution, but the dataset card asks
that users cite the source, and that request is honored here:

> Zhang et al. (2025). *Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas.* bioRxiv.

Dataset: https://huggingface.co/datasets/tahoebio/Tahoe-100M

The tables in this repository are summary statistics (gene symbol, `log2FoldChange`,
`lfcSE`, `pvalue`, `padj`, `baseMean`) computed from that source. They contain no
per-cell data. The `drug_metadata` and `moa-fine` annotation fields of the source
dataset, which the card notes are partly derived from MedChemExpress and from GPT
annotation, were **not** used and are not reproduced here.

### External validation: NCBI GEO

Seven publicly available RNA-seq series: **GSE241672, GSE256433, GSE280446,
GSE282022, GSE301803, GSE305867, GSE351741**. Only derived scoring summaries are
redistributed here (`out/geo/`); the raw count matrices are not, and should be
obtained from GEO directly. Gene identifier mapping used official HGNC
Ensembl-to-symbol tables.

### Model: `google/cellgemma-e4b`

Apache 2.0. No model weights are redistributed here. The 572 generation outputs
produced in this study are the author's own work and are included in the Zenodo
archive (see `README.md`); this repository ships the scored summaries only.

## Standing limitation

Every measurement in this work is **in vitro, in cancer cell lines, at 0.01–50 µM**.
Nothing in this repository supports any health, dietary or therapeutic claim, and no
such claim is made or implied. The compounds studied are chemical probes for a
software model, not interventions. Research use only.
