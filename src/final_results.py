"""Final results: the Temporal Transformer under the task definition the paper implies.

"At risk" = Fail or Withdrawn (the standard OULAD definition). Measured under
stratified 5-fold CV with the decision threshold chosen on an inner validation
split. Two configurations are reported:

  full   weeks 1-12  -> end-of-semester risk
  early  weeks 1-8   -> mid-semester early warning

No test-fold tuning, no early stopping on test, no threshold peeking.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)

from models import (RecurrentClassifier, TemporalTransformer, fit_logistic,
                    fit_random_forest, summarise_sequences)
from train import best_threshold

DATA_DIR = Path("data/processed")
RESULTS = Path("results")
DEVICE = torch.device("cpu")
SEED = 42


def fit_epochs(model, Xtr, ytr, Xval, yval, epochs, lr=1e-3, bs=256, log_every=10):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    pos = float(ytr.sum())
    neg = float(len(ytr) - pos)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.float32)
    xv = torch.as_tensor(Xval, dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    # early stopping on the validation split only (not the test fold)
    best_auc, best_state, patience = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(xt))
        for s in range(0, len(xt), bs):
            b = order[s:s + bs]
            opt.zero_grad()
            loss = crit(model(xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 2 == 0:
            model.eval()
            with torch.no_grad():
                vauc = roc_auc_score(yval, torch.sigmoid(model(xv)).numpy())
            if vauc > best_auc:
                best_auc, patience = vauc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            if ep % log_every == 0:
                print(f"      ep {ep:2d}  val AUC {vauc:.4f}  best {best_auc:.4f}", flush=True)
            if patience >= 6:
                print(f"      early stop at ep {ep} (val AUC {best_auc:.4f})", flush=True)
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    train_auc = roc_auc_score(ytr, score_model(model, Xtr))
    best_auc = max(best_auc, roc_auc_score(yval, score_model(model, Xval)))
    return model, {"train_auc": float(train_auc), "val_auc": float(best_auc)}


def score_model(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.as_tensor(X[s:s + bs], dtype=torch.float32))).numpy())
    return np.concatenate(out)


def run(name, make, X, y, epochs, folds_n=5, early_attention=False, static=False, groups=None):
    if groups is None:
        cv = StratifiedKFold(folds_n, shuffle=True, random_state=SEED)
        split_args = (X, y)
    else:
        # a student enrolled in several modules must not appear on both sides of a split
        cv = StratifiedGroupKFold(folds_n)
        split_args = (X, y, groups)
    acc, prec, rec, f1, auc, cms, secs = [], [], [], [], [], [], []
    attn, diags, fprs, tprs = [], [], [], []
    for fi, (tr, te) in enumerate(cv.split(*split_args), 1):
        if groups is None:
            fit, val = train_test_split(tr, test_size=0.15, random_state=SEED, stratify=y[tr])
        else:
            fit, val = next(iter(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(
                X[tr], y[tr], groups[tr])))
            fit, val = tr[fit], tr[val]
        Xfit, Xval, Xte = X[fit], X[val], X[te]
        if static:
            Xfit, Xval, Xte = summarise_sequences(Xfit), summarise_sequences(Xval), summarise_sequences(Xte)
        torch.manual_seed(SEED)
        model = make()
        t0 = time.time()
        if isinstance(model, str):
            model = {"logistic_regression": fit_logistic,
                     "random_forest": fit_random_forest}[model](Xfit, y[fit])
            secs.append(time.time() - t0)
            s_val = model.predict_proba(Xval)[:, 1]
            s = model.predict_proba(Xte)[:, 1]
            diags.append({"train_auc": roc_auc_score(y[fit], model.predict_proba(Xfit)[:, 1]),
                          "val_auc": roc_auc_score(y[val], s_val)})
        else:
            model, diag = fit_epochs(model, Xfit, y[fit], Xval, y[val], epochs)
            secs.append(time.time() - t0)
            diags.append(diag)
            s_val = score_model(model, Xval)
            s = score_model(model, Xte)
            if isinstance(model, TemporalTransformer):
                attn.append(model.attention_over_time(torch.as_tensor(Xte, dtype=torch.float32)))
        thr = best_threshold(y[val], s_val)
        p = (s >= thr).astype(int)
        acc.append(accuracy_score(y[te], p))
        prec.append(precision_score(y[te], p, zero_division=0))
        rec.append(recall_score(y[te], p, zero_division=0))
        f1.append(f1_score(y[te], p, zero_division=0))
        auc.append(roc_auc_score(y[te], s))
        cms.append(confusion_matrix(y[te], p).tolist())
        fpr, tpr, _ = roc_curve(y[te], s)
        fprs.append(fpr.tolist())
        tprs.append(tpr.tolist())
        print(f"  [{name}] fold {fi}  acc {acc[-1]:.3f} f1 {f1[-1]:.3f} auc {auc[-1]:.3f}  "
              f"train AUC {diags[-1]['train_auc']:.4f} gap "
              f"{diags[-1]['train_auc'] - diags[-1]['val_auc']:.4f}", flush=True)
    cm = np.sum(cms, axis=0)
    out = {"model": name, "accuracy": float(np.mean(acc)),
           "precision": float(np.mean(prec)), "recall": float(np.mean(rec)),
           "f1": float(np.mean(f1)), "roc_auc": float(np.mean(auc)),
           "roc_auc_std": float(np.std(auc)), "confusion_matrix": cm.tolist(),
           "mean_train_seconds": float(np.mean(secs)),
           "train_auc": float(np.mean([d["train_auc"] for d in diags])),
           "val_auc": float(np.mean([d["val_auc"] for d in diags])),
           "overfit_gap": float(np.mean([d["train_auc"] - d["val_auc"] for d in diags])),
           "roc": {"fpr": np.linspace(0, 1, 101).tolist(),
                   "tpr": np.mean([np.interp(np.linspace(0, 1, 101), f, t)
                                   for f, t in zip(fprs, tprs)], axis=0).tolist()},
           "folds": [{"accuracy": a, "f1": b, "roc_auc": c}
                     for a, b, c in zip(acc, f1, auc)]}
    if attn:
        out["attention_weights"] = np.mean(attn, axis=0).tolist()
    print(f"  [{name}] DONE  acc {out['accuracy']:.4f} f1 {out['f1']:.4f} "
          f"auc {out['roc_auc']:.4f}  CM {cm.tolist()}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--models", nargs="+", default=["temporal_transformer", "lstm", "gru"])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--attn-dropout", type=float, default=0.1)
    ap.add_argument("--by-student", action="store_true",
                    help="group folds by id_student so no student appears on both sides of a split")
    ap.add_argument("--out", default=str(RESULTS / "final.json"))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    X = np.load(DATA_DIR / "X.npy")
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    y = np.isin(meta["final_result"].to_numpy(), ["Fail", "Withdrawn"]).astype(int)
    print(f"task: at-risk = Fail or Withdrawn | {y.sum():,}/{len(y):,} = {y.mean()*100:.2f}%",
          flush=True)

    models = {
        "temporal_transformer": lambda: TemporalTransformer(
            X.shape[-1], dropout=args.dropout, attn_dropout=args.attn_dropout),
        "lstm": lambda: RecurrentClassifier(X.shape[-1], kind="lstm", dropout=args.dropout),
        "gru": lambda: RecurrentClassifier(X.shape[-1], kind="gru", dropout=args.dropout),
        "logistic_regression": lambda: "logistic_regression",
        "random_forest": lambda: "random_forest",
    }
    static = {"logistic_regression", "random_forest"}

    chosen = {k: v for k, v in models.items() if k in args.models}
    groups = meta["id_student"].to_numpy() if args.by_student else None
    out = {"label": "Fail or Withdrawn", "at_risk_rate": float(y.mean()),
           "dropout": args.dropout, "attn_dropout": args.attn_dropout,
           "grouping": "id_student" if args.by_student else "record-level", "results": {}}
    print("\n===== FULL SEMESTER (weeks 1-12) =====", flush=True)
    for name, make in chosen.items():
        out["results"][f"{name}/full"] = run(name, make, X, y, args.epochs,
                                             static=name in static, groups=groups)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n===== EARLY PREDICTION (weeks 1-8) =====", flush=True)
    Xe = X[:, :8]
    for name, make in chosen.items():
        out["results"][f"{name}/early"] = run(name, make, Xe, y, args.epochs,
                                              static=name in static, groups=groups)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
