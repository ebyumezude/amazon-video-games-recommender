import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

stats = json.loads(Path("model/stats.json").read_text())
table = pd.read_csv("model/metrics.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, title, labels, values, fmt in [
    (axes[0], "Game reviews by star rating", ["5 stars", "4", "3", "2", "1"],
     stats["ratings"][::-1], "{:,.0f}"),
    (axes[1], "Ranking quality · NDCG@10", table.Model, table["NDCG@10"], "{:.4f}")
]:
    bars = ax.barh(labels, values, height=.58, color=["#087c71"] + ["#506489"]*(len(labels)-1))
    ax.bar_label(bars, labels=[fmt.format(x) for x in values], padding=5)
    ax.set_xlim(0, max(values)*1.32)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", weight="bold", pad=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
fig.savefig("benchmark.png", dpi=160)
