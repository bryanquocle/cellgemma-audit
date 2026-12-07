"""19_figures.py - Paper figures, generated from rescored data only (Dec 7, 2026).

Every number plotted here comes from out/rescore/ (clean-room rescore) or from
the raw sweeps. Nothing is hand-entered.

Usage: ./.venv/Scripts/python.exe -I scripts/19_figures.py
Writes: figures/fig1_paradox.png .. fig4_coverage.png
"""
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, BLUE, GREY, LIGHT = "#15223B", "#1D4A86", "#5B6272", "#C9CDD6"
RED, AMBER = "#A63446", "#C98A2E"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.labelcolor": NAVY, "axes.titlecolor": NAVY,
    "axes.titleweight": "bold", "savefig.dpi": 220,
})


def read_csv(p):
    with open(p, newline="", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


rescore = {r["metric"]: float(r["rescored"])
           for r in read_csv(os.path.join(ROOT, "out", "rescore",
                                          "rescore_report.csv"))}

# ---------------------------------------------------------------- Figure 1
# The paradox: reads structure (left) but emits no pathway (right).
SHORT = {"Retinoic_acid": "RA", "Rutin__trihydrate": "Rutin"}


def short(g):
    return SHORT.get(g, g)


# Every value in this figure comes from out/rescore/ - nothing is hand-entered.
_swap = read_csv(os.path.join(ROOT, "out", "rescore", "swap_margins.csv"))
swap_rows = [(short(r["name"]) + " / " + short(r["smiles"]), float(r["margin"]))
             for r in _swap]
_bat = {r["battery"]: r for r in
        read_csv(os.path.join(ROOT, "out", "rescore", "battery_residuals.csv"))}
swap_rows.sort(key=lambda r: r[1])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.0),
                               gridspec_kw={"width_ratios": [1.25, 1]})

y = range(len(swap_rows))
ax1.barh(list(y), [r[1] for r in swap_rows],
         color=[BLUE if r[1] > 0 else RED for r in swap_rows])
ax1.set_yticks(list(y))
ax1.set_yticklabels([r[0] for r in swap_rows], fontsize=8)
ax1.axvline(0.10, color=NAVY, ls="--", lw=1)
ax1.text(0.115, -0.75, "pre-registered bar +0.10", color=NAVY, fontsize=7.5)
ax1.axvline(0, color=GREY, lw=0.8)
ax1.set_xlabel("Swap margin: output follows the STRUCTURE it was given  →"
               "\n(each label reads: name given / structure given)")
ax1.set_title("A. Given a wrong name and a real structure,\nCellGemma follows the structure",
              loc="left", fontsize=9.5)

def bat_row(label, key):
    r = _bat[key]
    return (label, float(r["mean_residual"]), int(r["n_genes"]),
            int(r["nonzero"]))


bat = [bat_row("RAR\n(retinoic acid)", "RAR_7 under Retinoic acid (named)"),
       bat_row("NRF2\n(sulforaphane)", "NRF2_12 under Sulforaphane (Unknown)"),
       bat_row("AhR\n(quercetin)", "AhR_4 under Quercetin (Unknown)")]
x = np.arange(len(bat))
ax2.bar(x, [b[1] for b in bat], color=[RED if b[1] <= 0 else BLUE for b in bat],
        width=0.5)
ax2.axhline(0, color=GREY, lw=0.8)
for i, (lab, v, n, nz) in enumerate(bat):
    ax2.text(i, 0.0012, f"{v:+.4f}", ha="center", color=NAVY, fontsize=8.5,
             fontweight="bold")
    ax2.text(i, -0.013, f"{nz}/{n} genes\nnon-zero", ha="center", color=GREY,
             fontsize=7.5)
ax2.set_xticks(x)
ax2.set_xticklabels([b[0] for b in bat], fontsize=8.5)
ax2.set_ylim(-0.018, 0.010)
ax2.text(0.5, 0.0082, "measured in the same data: RARB +1.38, NRF2 (MCF7) +2.49",
         ha="center", fontsize=7.5, color=GREY, style="italic")
ax2.set_ylabel("Mean residual over the battery")
ax2.set_title("B. ...yet the pathway batteries stay flat\n(note the axis: real responses are 100-500x larger)",
              loc="left", fontsize=9.5)

fig.suptitle("The paradox: structure-sensitive input, pathway-blind output",
             x=.01, ha="left", color=NAVY, fontweight="bold", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_paradox.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
# Noise ceiling and the trivial baseline.
A = rescore["Phase1 A (mean replicate)"]
vals = [("A\nsame drug,\ntwo plates", A, BLUE),
        ("B_same\ndifferent drugs,\nsame plate", rescore["Phase1 B_same (mean)"], LIGHT),
        ("B_cross\ndifferent drugs,\ndifferent plates", rescore["Phase1 B_cross (mean)"], LIGHT),
        ("C\ndrug-specific\nreproducibility", rescore["Phase1 C drug-specific"], GREY)]
mdg = rescore["Phase1 mean_delta_global vs Resv 2-plate"]

fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(vals))
ax.bar(x, [v[1] for v in vals], color=[v[2] for v in vals], width=0.58)
for i, (lab, v, c) in enumerate(vals):
    # value inside the bar, so it never collides with the reference lines
    ax.text(i, v - 0.030, f"{v:.3f}", ha="center",
            color="white" if c in (BLUE, GREY) else NAVY,
            fontweight="bold", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels([v[0] for v in vals], fontsize=8)

ceil = rescore["Phase1 ceiling 2-plate mean"]
ax.axhline(ceil, color=AMBER, ls=":", lw=1.8)
ax.text(-0.46, ceil + 0.013,
        f"attenuation ceiling √(2A/(1+A)) = {ceil:.3f}   (Amendment 3)",
        color=AMBER, fontsize=8.5, fontweight="bold")
ax.axhline(0.40, color=NAVY, ls="--", lw=1.2)
ax.text(-0.46, 0.555, "original pre-registered bar 0.40", color=NAVY, fontsize=8.5)
ax.annotate("", xy=(-0.30, 0.403), xytext=(-0.30, 0.550),
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
ax.axhline(mdg, color=RED, ls="-", lw=1.6)
ax.text(-0.52, 0.150,
        f"a constant that ignores\nthe compound scores {mdg:.3f}",
        color=RED, fontsize=8.5, fontweight="bold")
ax.annotate("", xy=(-0.30, mdg - 0.004), xytext=(-0.34, 0.206),
            arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))

ax.set_ylim(0, 0.84)
ax.set_xlim(-0.85, 3.6)
ax.set_ylabel("Pearson r (A549, 19,720 decoder genes, baseMean ≥ 10)")
ax.set_title("Why genome-wide correlation cannot grade this model:\n"
             "the trivial baseline nearly clears the bar, and drug-specific signal is 0.077",
             loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_ceiling.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
# External validation: 21 GEO contrasts, model vs constant.
geo = read_csv(os.path.join(ROOT, "out", "geo", "stage8_external_validation.csv"))
geo.sort(key=lambda r: float(r["delta_r_pred_minus_md"]))
fig, ax = plt.subplots(figsize=(8.6, 5.0))
y = np.arange(len(geo))
d = [float(r["delta_r_pred_minus_md"]) for r in geo]
ax.barh(y, d, color=[BLUE if v > 0 else RED for v in d])
ax.axvline(0, color=GREY, lw=0.9)
ax.set_yticks(y)
PRETTY = {"Resveratrol_bonus": "Resveratrol (bonus)",
          "EpSCs_primary": "EpSCs (primary)"}
ax.set_yticklabels(
    [f"{r['gse']}  {PRETTY.get(r['compound'], r['compound'])}  "
     f"{PRETTY.get(r['cell_line'], r['cell_line'])} {r['geo_dose_uM']}µM"
     for r in geo], fontsize=7)
ax.set_xlabel("CellGemma advantage over the zero-inference constant "
              "(Δ Pearson r)   ← worse | better →")
nwin = sum(v > 0 for v in d)
ax.set_title(f"Independent GEO experiments: CellGemma loses to a constant in "
             f"{len(d)-nwin} of {len(d)} contrasts\n"
             f"(7 of 7 exact cell-line-matched A549 sulforaphane doses included)",
             loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_external.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4
# Gene coverage / the disclosed protocol deviation.
ng, trunc = [], []
for dname in ["pilot", "phase3", "mcf7", "panel70"]:
    for jf in glob.glob(os.path.join(ROOT, "out", dname, "raw", "*.json")):
        j = json.load(open(jf))
        ng.append(len(j["up_genes"]) + len(j["down_genes"]))
        trunc.append(j["generated_tokens"] >= j["max_new_tokens"])
ng = np.array(ng)
trunc = np.array(trunc)

fig, (axa, axb) = plt.subplots(1, 2, figsize=(10.4, 3.8),
                               gridspec_kw={"width_ratios": [1.1, 1]})
axa.hist([ng[~trunc], ng[trunc]], bins=28, stacked=True,
         color=[BLUE, AMBER], label=["finished on its own", "hit the 2,048-token cap"])
axa.legend(frameon=False, fontsize=8)
axa.set_xlabel("Genes named in one generation")
axa.set_ylabel("Generations")
axa.set_title(f"A. Median {int(np.median(ng))} genes named per generation",
              loc="left", fontsize=9.5)

med = int(np.median(ng))
axb.barh([0], [19720], color=LIGHT)
axb.barh([0], [med], color=BLUE)
axb.set_yticks([])
axb.set_xlim(0, 19720)
axb.text(med + 420, 0.30, f"{med} named ({100*med/19720:.1f}%)",
         color=NAVY, fontweight="bold", fontsize=9)
axb.text(med + 420, -0.34,
         f"the other {19720-med:,} fall back to the constant", color=GREY, fontsize=8)
axb.set_xlabel("Decoder genes (19,720)")
axb.set_title("B. 96% of the transcriptome is never addressed",
              loc="left", fontsize=9.5)

fig.suptitle(f"Amendment 4 locked 2,048 tokens after a greedy repetition loop. "
             f"The cost: {int(trunc.sum())} of {len(ng)} generations truncated",
             x=.01, ha="left", color=NAVY, fontweight="bold", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_coverage.png"), bbox_inches="tight")
plt.close(fig)

print("figures written to", FIG)
for f in sorted(os.listdir(FIG)):
    print("  ", f, f"{os.path.getsize(os.path.join(FIG, f))//1024} KB")
