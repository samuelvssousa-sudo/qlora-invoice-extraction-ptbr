"""Builds docs/img/results_en.png (README chart) from results/metricas.json."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d8dcd4", "xtick.color": "#4a524a", "ytick.color": "#8a8f86"})
INK, MUTED = "#101810", "#b4b9b0"
M = json.loads((ROOT / "results" / "metricas.json").read_text())
B, F = M["base"], M["finetuned"]
fmt = lambda x: f"{x:.0f}%" if x == int(x) else f"{x:.1f}%"
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [4, 2]}, sharey=True)
panels = [
    ("Same 100 test documents, same prompt, same 4-bit model", [("Valid schema", B["total"]["schema_ok"], F["total"]["schema_ok"]), ("Field accuracy", B["total"]["acerto_campos"], F["total"]["acerto_campos"]),
      ("Exact match\n(all 11 fields)", B["total"]["documento_exato"], F["total"]["documento_exato"]), ("Amounts add up", B["total"]["valores_coerentes"], F["total"]["valores_coerentes"])]),
    ("Exact match by layout", [("Seen in\ntraining", B["modelos_vistos"]["documento_exato"], F["modelos_vistos"]["documento_exato"]), ("Never seen\n(held out)", B["modelos_novos"]["documento_exato"], F["modelos_novos"]["documento_exato"])]),
]
for ax, (title, rows) in zip(axs, panels):
    x = np.arange(len(rows)); w = 0.36
    ax.bar(x - w / 2 - .01, [r[1] for r in rows], w, color=MUTED, label="Base model", zorder=3)
    ax.bar(x + w / 2 + .01, [r[2] for r in rows], w, color=INK, label="Fine-tuned (QLoRA)", zorder=3)
    for i, r in enumerate(rows):
        ax.text(i - w / 2, r[1] + 2, fmt(r[1]), ha="center", fontsize=8.5, color="#4a524a")
        ax.text(i + w / 2, r[2] + 2, fmt(r[2]), ha="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=8)
    ax.grid(axis="y", color="#eceee9", lw=.7, zorder=0); ax.tick_params(length=0)
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
axs[1].legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 1.08), ncol=1)
plt.tight_layout(); plt.savefig(ROOT / "docs" / "img" / "results_en.png", dpi=200, facecolor="white"); print("ok")
