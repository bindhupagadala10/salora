"""
Plot Multi-Seed PEFT Comparison

Produces a 3-panel grouped bar chart (one panel per target: WANLI,
ANLI R1, ANLI R2) comparing mean accuracy +/- std across 3 seeds
(42, 123, 2024) for each allocation method, visualizing Table tab:peft
(Sec. results-e / Multi-seed application to real LoRA training).

Same-seed replicate runs (e.g. Drift-MMD / ANLI R1 / seed 42, run once
on a local Mac and once on Colab) are averaged before the per-seed
value is used, matching the text's treatment in main.tex.

Author:
Bindhu Pagadala
"""

from pathlib import Path
from collections import defaultdict
import statistics as st
import csv

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results/experiments.csv")
OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = ["wanli", "anli_r1", "anli_r2"]
TARGET_LABELS = {"wanli": "WANLI", "anli_r1": "ANLI R1", "anli_r2": "ANLI R2"}
METHODS = ["uniform", "salora_mmd", "salora_sinkhorn", "random", "inverse_mmd", "inverse_sinkhorn"]
METHOD_LABELS = {
    "uniform": "Uniform",
    "salora_mmd": "Drift-MMD",
    "salora_sinkhorn": "Drift-Sinkhorn",
    "random": "Random",
    "inverse_mmd": "Inverse-MMD",
    "inverse_sinkhorn": "Inverse-Sinkhorn",
}

with open(RESULTS, newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["Experiment"] == "SALoRA Matrix"]

by_tms = defaultdict(list)
for r in rows:
    key = (r["Target"], r["Method"], int(float(r["Seed"])))
    by_tms[key].append(float(r["Accuracy"]))

seed_mean = {k: st.mean(v) for k, v in by_tms.items()}

by_tm = defaultdict(list)
for (t, m, s), v in seed_mean.items():
    by_tm[(t, m)].append(v)

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharex=False)

for ax, target in zip(axes, TARGETS):
    means = [st.mean(by_tm[(target, m)]) * 100 for m in METHODS]
    stds = [st.stdev(by_tm[(target, m)]) * 100 for m in METHODS]
    x = np.arange(len(METHODS))
    colors = ["#4C72B0"] + ["#DD8452"] * (len(METHODS) - 1)
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(means[0], color="#4C72B0", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=45, ha="right", fontsize=8)
    ax.set_title(TARGET_LABELS[target])
    ax.set_ylabel("Accuracy (%)")
    span = max(means) - min(means)
    pad = max(span * 1.5, 0.3)
    ax.set_ylim(min(means) - pad - max(stds), max(means) + pad + max(stds))
    ax.grid(True, axis="y", alpha=0.3)

fig.suptitle("3-seed LoRA accuracy by allocation method (mean $\\pm$ std); dashed line = uniform baseline")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT / "peft_comparison.png", dpi=200)
print(f"Saved {OUT / 'peft_comparison.png'}")
