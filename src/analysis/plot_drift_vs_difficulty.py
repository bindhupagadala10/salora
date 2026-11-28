"""
Plot Drift Magnitude vs. Zero-Shot Adaptation Difficulty

Produces a two-panel scatter (Mean MMD vs. accuracy, Mean Sinkhorn vs.
accuracy) for the four target domains, visualizing the dissociation
reported in Table tab:driftvsdiff (Sec. results-d): ANLI R3 is the
hardest target by accuracy yet shows the lowest measured drift.

Author:
Bindhu Pagadala
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path("results/drift_analysis/n950")
OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "WANLI": RESULTS / "mnli_vs_wanli.csv",
    "ANLI R1": RESULTS / "mnli_vs_anli_r1.csv",
    "ANLI R2": RESULTS / "mnli_vs_anli_r2.csv",
    "ANLI R3": RESULTS / "mnli_vs_anli_r3.csv",
}

# Zero-shot accuracy, Table tab:zeroshot
ACCURACY = {
    "WANLI": 60.88,
    "ANLI R1": 31.30,
    "ANLI R2": 30.10,
    "ANLI R3": 28.58,
}

mean_mmd = {}
mean_sinkhorn = {}
for name, path in FILES.items():
    df = pd.read_csv(path)
    enc = df[df["Layer_Name"].str.startswith("Encoder")]
    mean_mmd[name] = enc["MMD"].mean()
    mean_sinkhorn[name] = enc["Sinkhorn"].mean()

targets = list(FILES.keys())
colors = {"WANLI": "#4C72B0", "ANLI R1": "#DD8452", "ANLI R2": "#55A868", "ANLI R3": "#C44E52"}
# ANLI R1 and R2 sit almost on top of each other in both panels; offset their
# labels in opposite directions so they don't collide.
LABEL_OFFSET = {
    "WANLI": (6, 6),
    "ANLI R1": (10, -4),
    "ANLI R2": (10, -16),
    "ANLI R3": (6, 6),
}

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

for ax, (metric_name, metric_vals) in zip(
    axes, [("Mean MMD", mean_mmd), ("Mean Sinkhorn", mean_sinkhorn)]
):
    for t in targets:
        ax.scatter(
            ACCURACY[t], metric_vals[t], s=90, color=colors[t], zorder=3,
            label=t,
        )
        ax.annotate(
            t, (ACCURACY[t], metric_vals[t]),
            textcoords="offset points", xytext=LABEL_OFFSET[t], fontsize=9,
        )
    ax.set_xlabel("Zero-shot accuracy (%)")
    ax.set_ylabel(f"{metric_name} (layers 1-12)")
    ax.set_title(metric_name)
    ax.grid(True, alpha=0.3)
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.15 * (yhi - ylo))

axes[0].annotate(
    "hardest target,\nlow MMD drift", xy=(ACCURACY["ANLI R3"], mean_mmd["ANLI R3"]),
    xytext=(ACCURACY["ANLI R3"] + 6, mean_mmd["ANLI R3"] + 0.04),
    fontsize=8, color="#C44E52",
    arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1),
)
axes[1].annotate(
    "hardest target,\nlowest Sinkhorn drift", xy=(ACCURACY["ANLI R3"], mean_sinkhorn["ANLI R3"]),
    xytext=(ACCURACY["ANLI R3"] + 2, mean_sinkhorn["ANLI R3"] - 0.012),
    fontsize=8, color="#C44E52",
    arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1),
)

fig.suptitle("Drift magnitude does not track zero-shot adaptation difficulty")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / "drift_vs_difficulty.png", dpi=200)
print(f"Saved {OUT / 'drift_vs_difficulty.png'}")
