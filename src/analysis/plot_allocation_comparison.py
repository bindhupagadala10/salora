"""
Plot Per-Layer Rank Allocation Comparison (ANLI R1)

Regenerates Fig. 2 / Table IV's companion chart from the exact table
values (Table tab:allocation), using the paper's current terminology
(Drift-MMD / Drift-Sinkhorn) rather than the project's old internal
"SALoRA-MMD" / "SALoRA-Sinkhorn" names -- those were dropped paper-wide
after the naming collision with an unrelated published method (see
docs/literature/Related_Work.md, "Resolved -- naming collision"), but
this figure was never regenerated after that rename.

Author:
Bindhu Pagadala
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Table tab:allocation, ANLI R1, R_total = 96
LAYERS = list(range(1, 13))
UNIFORM =        [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8]
DRIFT_MMD =      [8, 9, 8, 8, 8, 9, 9, 8, 8, 8, 7, 6]
DRIFT_SINKHORN = [8, 5, 5, 5, 5, 6, 6, 8, 10, 10, 12, 16]

assert sum(UNIFORM) == sum(DRIFT_MMD) == sum(DRIFT_SINKHORN) == 96

x = np.arange(len(LAYERS))
width = 0.27

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - width, UNIFORM, width, label="Uniform", color="#808080")
ax.bar(x, DRIFT_MMD, width, label="Drift-MMD", color="#4C72B0")
ax.bar(x + width, DRIFT_SINKHORN, width, label="Drift-Sinkhorn", color="#C44E52")

ax.set_xlabel("Encoder layer")
ax.set_ylabel("Allocated LoRA rank")
ax.set_title(r"Per-layer rank allocation, ANLI R1 ($R_{total} = 96$)")
ax.set_xticks(x)
ax.set_xticklabels(LAYERS)
ax.legend(loc="upper left", ncol=3, frameon=True)
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "allocation_comparison.png", dpi=200)
print(f"Saved {OUT / 'allocation_comparison.png'}")
