"""Chart baseline vs final from saved results (reads results/test_evaluations.json; no test re-evaluation)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "results"
ev = json.loads((OUT / "test_evaluations.json").read_text())
b, f = ev["baseline"], ev["final"]
C_BASE, C_FINAL = "#8c96a3", "#2a6fdb"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})

metrics = [("f2", "F2 (objetivo)"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("precision", "Precisión")]
x = range(len(metrics))
w = 0.38
for i, (k, _) in enumerate(metrics):
    ax1.bar(i - w / 2, b[k], w, color=C_BASE, label="Baseline" if i == 0 else None)
    ax1.bar(i + w / 2, f[k], w, color=C_FINAL, label="Final" if i == 0 else None)
    d = f[k] - b[k]
    ax1.text(i - w / 2, b[k] + .01, f"{b[k]:.2f}", ha="center", fontsize=9)
    ax1.text(i + w / 2, f[k] + .01, f"{f[k]:.2f}", ha="center", fontsize=9)
    ax1.text(i, 0.93, f"{d:+.2f}", ha="center", fontsize=11, fontweight="bold",
             color="#1a8a4a" if d > 0 else "#c0392b")
ax1.set_xticks(list(x), [m[1] for m in metrics])
ax1.set_ylim(0, 1.0)
ax1.set_title("Métricas en test: lo que mejora (verde) y lo que empeora (rojo)")
ax1.legend(loc="lower left")

labels = ["Churners\ndetectados (TP)", "Churners\nperdidos (FN)", "Falsas\nalarmas (FP)", "Aciertos\nno-churn (TN)"]
keys = ["tp", "fn", "fp", "tn"]
for i, k in enumerate(keys):
    ax2.bar(i - w / 2, b[k], w, color=C_BASE)
    ax2.bar(i + w / 2, f[k], w, color=C_FINAL)
    ax2.text(i - w / 2, b[k] + 12, b[k], ha="center", fontsize=9)
    ax2.text(i + w / 2, f[k] + 12, f[k], ha="center", fontsize=9)
ax2.set_xticks(range(4), labels, fontsize=9)
ax2.set_ylim(0, 1050)
ax2.set_title("Matriz de confusión (1 409 clientes)")

for a in (ax1, ax2):
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Baseline vs modelo optimizado — mejora en recall a costa de más falsas alarmas", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "baseline_vs_final.png", dpi=150)
