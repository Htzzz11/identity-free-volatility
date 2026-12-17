"""Figure: MSE against the share of prediction variance explained by the ticker.
Reads report/numbers/dec_2021_2023.csv. Exclude residual models whose forecasts add STPEV back.
Run from the repo root: uv run --with matplotlib python report/figures/identity_vs_mse.py"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, MUTED, GRAY, BLUE = "#0b0b0b", "#52514e", "#8a8984", "#2a78d6"
# model: (label, dx, dy, horizontal alignment)
LABELS = {
    "pev": ("PEV", 7, -3, "left"), "stpev": ("STPEV", 0, 8, "center"),
    "random_all": ("Random(All)", 7, -3, "left"), "random_ticker": ("Random(Ticker)", 0, 8, "center"),
    "openai_mlp": ("OpenAI emb.", 7, -3, "left"), "summary_sonnet-5-5_mlp": ("Sonnet sum.", -7, 4, "right"),
    "summary_haiku-5-5_mlp": ("Haiku sum.", 7, 2, "left"), "tfidf_ridge": ("TF-IDF + ridge", -7, -3, "right"),
    "hier_frozen_deberta": ("Ours, frozen", 7, 3, "left"), "e2e": ("Ours, end to end", 0, -14, "center"),
}
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5.4, 3.2))
ax.axvline(0.358, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(0.35, 0.2375, "true labels", color=MUTED, ha="right", va="bottom", fontsize=8)
for r in csv.DictReader(open(HERE.parent / "numbers" / "dec_2021_2023.csv")):
    if r["model"] not in LABELS:
        continue
    name, dx, dy, ha = LABELS[r["model"]]
    x, y, ours = float(r["tickerR2"]), float(r["mse"]), name.startswith("Ours")
    ax.scatter(x, y, s=46, color=BLUE if ours else GRAY, marker="D" if ours else "o", edgecolor="white", lw=1, zorder=3)
    ax.annotate(name, (x, y), (dx, dy), textcoords="offset points", ha=ha, color=INK,
                fontweight="bold" if ours else "normal", fontsize=8)
ax.set(xlim=(-0.04, 1.06), ylim=(0.235, 0.34), xlabel="Share of prediction variance explained by ticker", ylabel="MSE (lower is better)")
ax.grid(color="#e6e5e1", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "identity_vs_mse.pdf")
