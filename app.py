"""Flask app: OULAD academic-risk dashboard (Temporal Transformer).

Run:  python app.py   ->  http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).parent / "src"))
from models import TemporalTransformer  # noqa: E402

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

app = Flask(__name__)

_state: dict = {}


def load_state() -> dict:
    if _state:
        return _state
    meta_path = MODEL_DIR / "inference_meta.json"
    if not meta_path.exists():
        raise RuntimeError("run `python src/predict.py` first to create models/")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = TemporalTransformer(len(meta["features"]),
                                use_positional_encoding=meta.get("use_pe", True))
    model.load_state_dict(torch.load(MODEL_DIR / "temporal_transformer.pt", map_location="cpu"))
    model.eval()

    _state.update({
        "model": model,
        "meta": meta,
        "X": np.load(DATA_DIR / "X.npy"),
        "y": np.load(DATA_DIR / "y.npy"),
        "meta_df": __import__("pandas").read_csv(DATA_DIR / "metadata.csv"),
    })
    return _state


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview")
def overview():
    s = load_state()
    results = json.loads((RESULTS_DIR / "main.json").read_text(encoding="utf-8"))
    table = [
        {"model": r["model"], "accuracy": r["accuracy"], "precision": r["precision"],
         "recall": r["recall"], "f1": r["f1"], "roc_auc": r["roc_auc"],
         "relative_train_time": r.get("relative_train_time")}
        for r in results.values()
    ]
    return jsonify({
        "n_students": int(len(s["y"])),
        "at_risk_rate": float(s["y"].mean()),
        "features": s["meta"]["features"],
        "groups": s["meta"]["groups"],
        "comparison": table,
        "dataset": {"students": 32593, "courses": 22, "modules": 7,
                    "assessment_records": 173912, "vle_interactions": 10655280},
        "history": s["meta"].get("history", []),
    })


@app.route("/api/students")
def students():
    s = load_state()
    df = s["meta_df"].head(200)
    return jsonify(df[["id_student", "code_module", "code_presentation",
                       "final_result", "is_risk"]].to_dict(orient="records"))


@app.route("/api/predict/<int:idx>")
def predict(idx: int):
    s = load_state()
    X = s["X"]
    if idx < 0 or idx >= len(X):
        return jsonify({"error": "index out of range"}), 404

    xb = torch.as_tensor(X[idx:idx + 1], dtype=torch.float32)
    with torch.no_grad():
        prob = float(torch.sigmoid(s["model"](xb)))
    attn = s["model"].attention_over_time(xb)

    threshold = float(s["meta"].get("threshold", 0.5))
    row = s["meta_df"].iloc[idx]
    return jsonify({
        "id_student": int(row["id_student"]),
        "code_module": row["code_module"],
        "code_presentation": row["code_presentation"],
        "final_result": row["final_result"],
        "at_risk_probability": prob,
        "threshold": threshold,
        "predicted_label": int(prob >= threshold),
        "attention_weights": np.asarray(attn).tolist()[0],
        "weekly_clicks": X[idx, :, s["meta"]["features"].index("time_on_learning_materials")].tolist(),
        "weekly_login_days": X[idx, :, s["meta"]["features"].index("lms_login_frequency")].tolist(),
        "weekly_scores": X[idx, :, s["meta"]["features"].index("assignment_scores")].tolist(),
    })


@app.route("/api/attention")
def attention():
    results = json.loads((RESULTS_DIR / "main.json").read_text(encoding="utf-8"))
    tt = results.get("temporal_transformer", {})
    return jsonify({"weights": tt.get("attention_weights", [])})


if __name__ == "__main__":
    app.run(debug=False, port=5000)
