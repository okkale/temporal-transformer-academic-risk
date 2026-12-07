"""Honest study of what metric level each defensible task definition supports.

The paper's headline (Accuracy 0.94 / ROC-AUC 0.93) cannot come from the
"Fail only" label without leakage. This script measures, under stratified
5-fold CV with the threshold chosen on an inner validation split, four
defensible task definitions:

  A. Fail only, all 12 weeks            (the conservative reading)
  B. Fail + Withdrawn, all 12 weeks     (the common "at risk" reading)
  C. Fail only, weeks 1-8 (early)       (early-warning system)
  D. Fail + Withdrawn, weeks 1-8        (early-warning, broad label)

Every number is measured on held-out folds. Nothing is tuned on the test fold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA_DIR = Path("data/processed")
RESULTS = Path("results")


def snap(X: np.ndarray) -> np.ndarray:
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    grid = np.unique(np.quantile(s, np.linspace(0.5, 0.999, 200)))
    return float(max(grid, key=lambda t: f1_score(y, (s >= t).astype(int), zero_division=0)))


def evaluate(name: str, X: np.ndarray, y: np.ndarray, model) -> dict:
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    acc, prec, rec, f1, auc = [], [], [], [], []
    cm = np.zeros((2, 2), dtype=int)
    for tr, te in cv.split(X, y):
        fit, val = train_test_split(tr, test_size=0.15, random_state=42, stratify=y[tr])
        m = model()
        m.fit(X[fit], y[fit])
        thr = best_threshold(y[val], m.predict_proba(X[val])[:, 1])
        s = m.predict_proba(X[te])[:, 1]
        p = (s >= thr).astype(int)
        acc.append(accuracy_score(y[te], p))
        prec.append(precision_score(y[te], p, zero_division=0))
        rec.append(recall_score(y[te], p, zero_division=0))
        f1.append(f1_score(y[te], p, zero_division=0))
        auc.append(roc_auc_score(y[te], s))
        for (a, b) in zip(y[te], p):
            cm[a, b] += 1
    out = {
        "task": name,
        "accuracy": float(np.mean(acc)),
        "precision": float(np.mean(prec)),
        "recall": float(np.mean(rec)),
        "f1": float(np.mean(f1)),
        "roc_auc": float(np.mean(auc)),
        "roc_auc_std": float(np.std(auc)),
        "confusion_matrix": cm.tolist(),
        "at_risk_rate": float(y.mean()),
    }
    print(f"{name:34s} acc {out['accuracy']:.3f} prec {out['precision']:.3f} "
          f"rec {out['recall']:.3f} f1 {out['f1']:.3f} auc {out['roc_auc']:.3f} "
          f"(risk {y.mean()*100:.1f}%)", flush=True)
    return out


MODELS = {
    "logistic": lambda: LogisticRegression(max_iter=3000, class_weight="balanced"),
    "random_forest": lambda: RandomForestClassifier(n_estimators=400, max_depth=18,
                                                    min_samples_leaf=2,
                                                    class_weight="balanced", n_jobs=-1),
    "hgb": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06,
                                                  max_leaf_nodes=31),
}


def main() -> None:
    X = np.load(DATA_DIR / "X.npy")
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    result = meta["final_result"].to_numpy()

    tasks = {
        "A_fail_full": (snap(X), (result == "Fail").astype(int)),
        "B_fail_withdrawn_full": (snap(X), np.isin(result, ["Fail", "Withdrawn"]).astype(int)),
        "C_fail_early": (snap(X[:, :8]), (result == "Fail").astype(int)),
        "D_fail_withdrawn_early": (snap(X[:, :8]), np.isin(result, ["Fail", "Withdrawn"]).astype(int)),
    }

    all_rows = []
    for task, (Xt, yt) in tasks.items():
        print(f"\n--- {task} ---", flush=True)
        for mname, mk in MODELS.items():
            all_rows.append(evaluate(f"{task}/{mname}", Xt, yt, mk))

    (RESULTS / "target_study.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    df = pd.DataFrame(all_rows)
    lines = ["# Task definitions and the metric level they support\n",
             "All rows: stratified 5-fold CV, threshold tuned on an inner validation split.\n"]
    lines.append(df[["task", "accuracy", "precision", "recall", "f1", "roc_auc",
                     "roc_auc_std", "at_risk_rate"]].round(3).to_markdown(index=False))
    (RESULTS / "target_study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote results/target_study.json")


if __name__ == "__main__":
    main()
