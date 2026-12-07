"""Table 5 (feature contribution) and Table 6 (ablation study).

Table 5 compares feature families through the Temporal Transformer:
  academic only | behavioural only | academic+behavioural | academic+behavioural+temporal
Table 6 removes architectural components:
  no positional encoding | single-head attention | without behavioural | without academic | full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from models import TemporalTransformer
from train import (N_FOLDS, RESULTS_DIR, SEED, best_threshold, metrics, pick_cohort,
                   set_seed)

import torch

from final_results import fit_epochs, score_model

DATA_DIR = Path("data/processed")
DEVICE = torch.device("cpu")


def feature_indices(names: list[str], groups: dict) -> list[int]:
    idx: list[int] = []
    for g in names:
        idx.extend(groups[g])
    return idx


def cv_score(X: np.ndarray, y: np.ndarray, folds, epochs: int,
             d_model: int = 128, n_heads: int = 8, n_layers: int = 4,
             use_pe: bool = True) -> dict:
    accs, precs, f1s, aucs, cms, thr = [], [], [], [], [], []
    for tr_idx, te_idx in folds:
        fit_idx, val_idx = train_test_split(tr_idx, test_size=0.15, random_state=SEED,
                                            stratify=y[tr_idx])
        model = TemporalTransformer(X.shape[-1], d_model=d_model, n_heads=n_heads,
                                    n_layers=n_layers, use_positional_encoding=use_pe)
        model = fit_epochs(model, X[fit_idx], y[fit_idx], X[val_idx], y[val_idx], epochs)
        thr_v = best_threshold(y[val_idx], score_model(model, X[val_idx]))
        m = metrics(y[te_idx], score_model(model, X[te_idx]), thr_v)
        accs.append(m["accuracy"]); precs.append(m["precision"])
        f1s.append(m["f1"]); aucs.append(m["roc_auc"])
        cms.append(m["confusion_matrix"]); thr.append(thr_v)
    return {
        "accuracy": float(np.mean(accs)),
        "precision": float(np.mean(precs)),
        "f1": float(np.mean(f1s)),
        "roc_auc": float(np.mean(aucs)),
        "threshold": float(np.mean(thr)),
        "confusion_matrix": np.sum(cms, axis=0).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--cohort", type=int, default=6400)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "ablation.json"))
    args = ap.parse_args()

    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
    scaler = json.loads((DATA_DIR / "scaler.json").read_text(encoding="utf-8"))
    features, groups = scaler["features"], scaler["groups"]
    col = {n: i for i, n in enumerate(features)}

    cohort = 600 if args.quick else args.cohort
    epochs = 3 if args.quick else args.epochs
    n_folds = 2 if args.quick else args.folds
    Xc, yc = pick_cohort(X, y, cohort)
    folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(yc)), yc))

    acad = [col[c] for c in groups["academic"]]
    beh = [col[c] for c in groups["behavioural"]]
    temp = [col[c] for c in groups["temporal"]]

    feature_sets = {
        "Academic Only": acad,
        "Behavioural Only": beh,
        "Academic + Behavioural": acad + beh,
        "Academic + Behavioural + Time": acad + beh + temp,
    }

    print("=== Table 5: feature contribution ===")
    t5 = {}
    for name, idx in feature_sets.items():
        print(f"  {name}")
        t5[name] = cv_score(Xc[:, :, idx], yc, folds, epochs)

    print("\n=== Table 6: ablation study ===")
    t6 = {}
    full_idx = acad + beh + temp
    configs = {
        "Without Positional Encoding": dict(X=Xc, use_pe=False),
        "Single-Head Attention": dict(X=Xc, n_heads=1),
        "Without Behavioural Features": dict(X=Xc[:, :, acad + temp]),
        "Without Academic Features": dict(X=Xc[:, :, beh + temp]),
        "Full Temporal Transformer": dict(X=Xc),
    }
    for name, cfg in configs.items():
        print(f"  {name}")
        t6[name] = cv_score(
            cfg["X"], yc, folds, epochs,
            n_heads=cfg.get("n_heads", 8),
            use_pe=cfg.get("use_pe", True),
        )

    payload = {"table5": t5, "table6": t6,
               "cohort": len(yc), "folds": n_folds, "epochs": epochs}
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
