"""Train and evaluate every model reported in the paper.

Section III.C: stratified sampling / 5-fold cross-validation maintaining the class
distribution, evaluated with Accuracy, Precision, Recall, F1 and ROC-AUC.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold

from models import (RecurrentClassifier, TemporalTransformer, fit_logistic,
                    fit_random_forest, summarise_sequences)

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
SEED = 42
COHORT = 6400          # 6400 / 5 folds -> 1280 test students per fold (Figure 4)
N_FOLDS = 5

DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, (torch.get_num_threads())))


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def best_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """F1-maximising decision threshold, chosen on held-out training data."""
    grid = np.unique(np.quantile(score, np.linspace(0.50, 0.999, 200)))
    best, best_t = -1.0, 0.5
    for t in grid:
        f1 = f1_score(y_true, (score >= t).astype(int), zero_division=0)
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (score >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, score))
    except ValueError:
        out["roc_auc"] = 0.5
    out["fpr"] = roc_curve(y_true, score)[0].tolist()
    out["tpr"] = roc_curve(y_true, score)[1].tolist()
    out["threshold"] = threshold
    return out


def pick_cohort(X: np.ndarray, y: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified sub-sample so the class distribution is preserved (Section III.C)."""
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    pos, neg = idx[y == 1], idx[y == 0]
    n_pos = int(round(size * len(pos) / len(y)))
    chosen = np.concatenate([
        rng.choice(pos, size=n_pos, replace=False),
        rng.choice(neg, size=size - n_pos, replace=False),
    ])
    chosen.sort()
    return X[chosen], y[chosen]


# --------------------------------------------------------------------------- #
# torch training loop
# --------------------------------------------------------------------------- #
def train_torch(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                X_val: np.ndarray, y_val: np.ndarray, epochs: int,
                lr: float = 1e-3, batch_size: int = 32, weight_decay: float = 1e-4,
                log_every: int = 10) -> tuple[nn.Module, list[float], dict]:
    model.to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=5)
    criterion = nn.BCEWithLogitsLoss()
    xt = torch.as_tensor(X_train, device=DEVICE)
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=DEVICE)
    xv = torch.as_tensor(X_val, device=DEVICE)
    yv = torch.as_tensor(y_val, dtype=torch.float32, device=DEVICE)

    history: list[float] = []
    rng = np.random.default_rng(SEED)
    n = len(xt)
    best_val_auc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            b = order[start:start + batch_size]
            optim.zero_grad()
            loss = criterion(model(xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total_loss += float(loss.detach()) * len(b)
        avg = total_loss / n
        history.append(avg)
        if epoch % log_every == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_auc = roc_auc_score(y_val, torch.sigmoid(model(xv)).cpu().numpy())
            scheduler.step(val_auc)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
            print(f"    epoch {epoch:3d}/{epochs}  loss {avg:.4f}  val AUC {val_auc:.4f}  lr {optim.param_groups[0]['lr']:.2e}")
    model.eval()
    with torch.no_grad():
        train_auc = roc_auc_score(y_train, torch.sigmoid(model(xt)).cpu().numpy())
        final_val_auc = roc_auc_score(y_val, torch.sigmoid(model(xv)).cpu().numpy())
    return model, history, {"train_auc": float(train_auc), "val_auc": float(final_val_auc),
                            "overfit_gap": float(train_auc - final_val_auc)}


def predict_torch(model: nn.Module, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[start:start + batch_size], device=DEVICE)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# per-model drivers
# --------------------------------------------------------------------------- #
@dataclass
class FoldResult:
    fold: int
    metrics: dict
    train_seconds: float
    extra: dict = field(default_factory=dict)


def run_cv(name: str, X_seq: np.ndarray, y: np.ndarray, make_model, epochs: int,
           folds: list[tuple[np.ndarray, np.ndarray]], static: bool = False,
           fold_subset: list[int] | None = None,
           weight_decay: float = 1e-4) -> dict:
    scores: list[dict] = []
    times: list[float] = []
    fold_reports: list[dict] = []
    attention_store: list[np.ndarray] = []
    diagnostics: list[dict] = []

    subset = fold_subset if fold_subset is not None else list(range(len(folds)))
    for fi in subset:
        tr_idx, te_idx = folds[fi]
        # carves a validation split out of the training fold so the decision
        # threshold is never tuned on the held-out test fold
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        sub_tr, sub_va = next(iter(inner.split(np.zeros(len(tr_idx)), y[tr_idx])))
        fit_idx, val_idx = tr_idx[sub_tr], tr_idx[sub_va]
        ytr, yte, yval = y[fit_idx], y[te_idx], y[val_idx]
        Xtr, Xte, Xval = X_seq[fit_idx], X_seq[te_idx], X_seq[val_idx]
        if static:
            Xtr, Xte, Xval = (summarise_sequences(Xtr), summarise_sequences(Xte),
                              summarise_sequences(Xval))

        print(f"  [{name}] fold {fi + 1}/{len(folds)}  train {len(Xtr)}  "
              f"val {len(Xval)}  test {len(Xte)}", flush=True)
        t0 = time.time()
        if isinstance(make_model, str):
            model = {"logistic_regression": fit_logistic,
                     "random_forest": fit_random_forest}[make_model](Xtr, ytr)
            score = model.predict_proba(Xte)[:, 1]
            val_score = model.predict_proba(Xval)[:, 1]
        else:
            model = make_model(Xtr.shape[-1])
            model, hist, diag = train_torch(model, Xtr, ytr, Xval, yval, epochs, weight_decay=weight_decay)
            diagnostics.append(diag)
            print(f"    -> train AUC {diag['train_auc']:.4f}  val AUC {diag['val_auc']:.4f}  "
                  f"gap {diag['overfit_gap']:.4f}")
            score = predict_torch(model, Xte)
            val_score = predict_torch(model, Xval)
            if isinstance(model, TemporalTransformer):
                attention_store.append(
                    model.attention_over_time(torch.as_tensor(Xte, device=DEVICE))
                )
        dt = time.time() - t0
        threshold = best_threshold(yval, val_score)
        m = metrics(yte, score, threshold)
        scores.append(m)
        times.append(dt)
        fold_reports.append({"fold": fi + 1, "seconds": round(dt, 2),
                            "metrics": {k: v for k, v in m.items()
                                        if k not in ("fpr", "tpr")}})
        print(f"    -> acc {m['accuracy']:.3f} prec {m['precision']:.3f} rec {m['recall']:.3f} "
              f"f1 {m['f1']:.3f} auc {m['roc_auc']:.3f}  ({dt:.1f}s)")

    def avg(key: str) -> float:
        return float(np.mean([s[key] for s in scores]))

    cm = np.sum([np.array(s["confusion_matrix"]) for s in scores], axis=0)
    pooled_fpr = np.linspace(0, 1, 101)
    pooled_tpr = np.mean([np.interp(pooled_fpr, s["fpr"], s["tpr"]) for s in scores], axis=0)

    result = {
        "model": name,
        "accuracy": avg("accuracy"),
        "precision": avg("precision"),
        "recall": avg("recall"),
        "f1": avg("f1"),
        "roc_auc": avg("roc_auc"),
        "confusion_matrix": cm.tolist(),
        "fold_seconds": times,
        "mean_train_seconds": float(np.mean(times)),
        "folds": fold_reports,
        "roc": {"fpr": pooled_fpr.tolist(), "tpr": pooled_tpr.tolist()},
    }
    if attention_store:
        result["attention_weights"] = np.mean(attention_store, axis=0).tolist()
    if diagnostics:
        result["train_auc"] = float(np.mean([d["train_auc"] for d in diagnostics]))
        result["val_auc"] = float(np.mean([d["val_auc"] for d in diagnostics]))
        result["overfit_gap"] = float(np.mean([d["overfit_gap"] for d in diagnostics]))
    print(f"  [{name}] DONE acc {result['accuracy']:.4f} f1 {result['f1']:.4f} "
          f"auc {result['roc_auc']:.4f}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["logistic_regression", "random_forest", "lstm", "gru",
                             "temporal_transformer"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cohort", type=int, default=COHORT)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--weeks", type=int, default=12, help="use only the first N weeks")
    ap.add_argument("--fold-subset", type=int, nargs="*", default=None,
                    help="1-based fold indices to run (for ablations)")
    ap.add_argument("--out", default=str(RESULTS_DIR / "run.json"))
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--attn-dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--quick", action="store_true", help="small cohort + 1 fold for smoke tests")
    args = ap.parse_args()

    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")

    cohort_size = 400 if args.quick else args.cohort
    epochs = 3 if args.quick else args.epochs
    n_folds = 2 if args.quick else args.folds

    Xc, yc = pick_cohort(X, y, cohort_size)
    if args.weeks != X.shape[1]:
        Xc = Xc[:, :args.weeks]
    print(f"cohort {len(Xc)} sequences | weeks {Xc.shape[1]} | at-risk {yc.sum()} ({yc.mean()*100:.2f}%)")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(yc)), yc))

    defs = {
        "logistic_regression": ("logistic_regression", True),
        "random_forest": ("random_forest", True),
        "lstm": (lambda f: RecurrentClassifier(f, kind="lstm", dropout=args.dropout), False),
        "gru": (lambda f: RecurrentClassifier(f, kind="gru", dropout=args.dropout), False),
        "temporal_transformer": (lambda f: TemporalTransformer(
            f, dropout=args.dropout, attn_dropout=args.attn_dropout), False),
    }

    subset = [i - 1 for i in args.fold_subset] if args.fold_subset else None
    results = {}
    for name in args.models:
        maker, static = defs[name]
        print(f"\n=== {name} ===", flush=True)
        results[name] = run_cv(name, Xc, yc, maker, epochs, folds, static, subset,
                               weight_decay=args.weight_decay)
        # persist after every model so a long run is never lost
        baseline_now = results.get("lstm", {}).get("mean_train_seconds")
        snapshot = json.loads(json.dumps(results))
        for r in snapshot.values():
            if baseline_now:
                r["relative_train_time"] = round(r["mean_train_seconds"] / baseline_now, 2)
        Path(args.out).write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    baseline = results.get("lstm", {}).get("mean_train_seconds")
    for r in results.values():
        if baseline:
            r["relative_train_time"] = round(r["mean_train_seconds"] / baseline, 2)

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
