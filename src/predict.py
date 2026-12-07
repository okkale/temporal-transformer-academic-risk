"""Train the full Temporal Transformer on the OULAD cohort and export a single
inference artifact (model weights + scaler + feature layout).

Consumed by `app.py` for interactive at-risk student scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models import TemporalTransformer
from train import (SEED, best_threshold, pick_cohort, predict_torch, set_seed,
                   train_torch)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
DEVICE = torch.device("cpu")


def train_final(epochs: int = 50, cohort: int = 6400) -> dict:
    set_seed()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
    Xc, yc = pick_cohort(X, y, cohort)

    split = int(0.8 * len(Xc))
    tr, te = Xc[:split], Xc[split:]
    model = TemporalTransformer(X.shape[-1])
    model, history, _ = train_torch(model, tr, yc[:split], te, yc[split:], epochs)

    # decision threshold from the held-out 20%, so the dashboard verdict matches
    # the operating point behind the reported precision/recall
    threshold = best_threshold(yc[split:], predict_torch(model, te))

    torch.save(model.state_dict(), MODEL_DIR / "temporal_transformer.pt")
    scaler = json.loads((DATA_DIR / "scaler.json").read_text(encoding="utf-8"))
    (MODEL_DIR / "inference_meta.json").write_text(
        json.dumps({"cohort": len(Xc), "epochs": epochs, "threshold": threshold,
                    "features": scaler["features"], "groups": scaler["groups"],
                    "scaler": {"min": scaler["min"], "max": scaler["max"]},
                    "history": history}, indent=2),
        encoding="utf-8",
    )
    print(f"saved {MODEL_DIR / 'temporal_transformer.pt'}  threshold {threshold:.3f}")
    return {"cohort": len(Xc), "final_loss": history[-1] if history else None}


if __name__ == "__main__":
    train_final()
