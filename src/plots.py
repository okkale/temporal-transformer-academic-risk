"""Generate every figure from the paper from results/*.json.

  Figure 1  Temporal Transformer architecture (schematic)
  Figure 2  Model performance comparison (accuracy / F1 / ROC-AUC bars)
  Figure 3  ROC curve comparison
  Figure 4  Confusion matrix comparison (Transformer / LSTM / Random Forest)
  Figure 5  Attention weights across semester weeks
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

PALETTE = {
    "logistic_regression": "#8C8C8C",
    "random_forest": "#4C72B0",
    "lstm": "#DD8452",
    "gru": "#55A868",
    "temporal_transformer": "#C44E52",
}
DISPLAY = {
    "logistic_regression": "Logistic\nRegression",
    "random_forest": "Random\nForest",
    "lstm": "LSTM",
    "gru": "GRU",
    "temporal_transformer": "Temporal\nTransformer",
}
ORDER = ["logistic_regression", "random_forest", "lstm", "gru", "temporal_transformer"]


def load(name: str = "final_all.json") -> dict:
    d = json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
    if "results" in d:
        return {k[: -len("/full")]: v for k, v in d["results"].items() if k.endswith("/full")}
    return d


def fig_performance(results: dict) -> None:
    models = [m for m in ORDER if m in results]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(models))
    w = 0.26
    for i, (key, label) in enumerate([("accuracy", "Accuracy"), ("f1", "F1-Score"),
                                      ("roc_auc", "ROC-AUC")]):
        vals = [results[m][key] for m in models]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label, edgecolor="black", linewidth=0.7,
                      color=["#6C8EBF", "#82B366", "#B85450"][i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in models], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure2_model_comparison.png", dpi=200)
    plt.close(fig)


def fig_roc(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for m in [x for x in ORDER if x in results]:
        r = results[m]
        ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=PALETTE[m], linewidth=2,
                label=f"{DISPLAY[m].replace(chr(10), ' ')} (AUC = {r['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure3_roc_curves.png", dpi=200)
    plt.close(fig)


def fig_confusion(results: dict) -> None:
    chosen = [m for m in ["temporal_transformer", "lstm", "random_forest"] if m in results]
    fig, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 4))
    if len(chosen) == 1:
        axes = [axes]
    for ax, m in zip(axes, chosen):
        cm = np.array(results[m]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=12,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not At-Risk", "At-Risk"], fontsize=8)
        ax.set_yticklabels(["Not At-Risk", "At-Risk"], fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(DISPLAY[m].replace("\n", " "))
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Confusion Matrix Comparison", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure4_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_attention(results: dict) -> None:
    if "temporal_transformer" not in results:
        return
    w = np.array(results["temporal_transformer"].get("attention_weights", []))
    if w.ndim > 1:
        w = w.mean(axis=0)
    if w.size == 0:
        return
    w = w / w.max()
    weeks = np.arange(1, len(w) + 1)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    peak = weeks[int(np.argmax(w))]
    colors = ["#C44E52" if 6 <= wk <= 8 else "#7B9EC7" for wk in weeks]
    bars = ax.bar(weeks, w, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvspan(5.5, 8.5, color="#C44E52", alpha=0.10)
    ax.annotate(f"Peak: Week {peak}", xy=(peak, w[peak - 1]),
                xytext=(peak + 1.1, min(1.02, w.max() + 0.05)),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=10)
    ax.set_xticks(weeks)
    ax.set_xlabel("Semester Week")
    ax.set_ylabel("Normalised Attention Weight")
    ax.set_title("Attention Weights Across Semester Weeks")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure5_attention_weights.png", dpi=200)
    plt.close(fig)


def fig_architecture() -> None:
    """Schematic of the proposed Temporal Transformer pipeline."""
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    stages = [
        ("Input\nSequences\n(12 weeks x 18)", "#DEEBF7"),
        ("Input\nEmbedding\n(d=128)", "#C6DBEF"),
        ("Positional\nEncoding", "#9ECAE1"),
        ("4 x Multi-Head\nSelf-Attention\n(8 heads)", "#6BAED6"),
        ("Feed-Forward\nNetwork\n(256)", "#4292C6"),
        ("LayerNorm\n+ Residual", "#2171B5"),
        ("Sigmoid Risk\nHead", "#C44E52"),
    ]
    x = 0.5
    step = 10.5
    for i, (label, colour) in enumerate(stages):
        ax.add_patch(plt.Rectangle((x, 1.0), 8.6, 1.6, facecolor=colour,
                                   edgecolor="black", linewidth=0.9, alpha=0.95))
        ax.text(x + 4.3, 1.8, label, ha="center", va="center", fontsize=8.5)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + step, 1.8), xytext=(x + 8.7, 1.8),
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
        x += step
    ax.set_xlim(0, x)
    ax.set_ylim(0.6, 3.0)
    ax.set_title("Temporal Transformer Architecture", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure1_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = load("main.json")
    fig_architecture()
    fig_performance(results)
    fig_roc(results)
    fig_confusion(results)
    fig_attention(results)
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
