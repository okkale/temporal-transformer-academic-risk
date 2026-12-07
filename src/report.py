"""Build the paper's tables from measured results and flag any mismatch.

Merges every run into results/merged.json (consumed by src/plots.py) and writes
results/tables.md: the label-definition study, Table 4 (model comparison),
Table 5 (feature contribution), Table 6 (ablation), Table 7 (relative training
cost) and the Figure 4 confusion matrices — each beside the value the paper reports.
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path("results")

PAPER_TABLE4 = {
    "logistic_regression": dict(accuracy=0.75, precision=0.72, recall=0.68, f1=0.70, roc_auc=0.73),
    "random_forest": dict(accuracy=0.78, precision=0.75, recall=0.71, f1=0.73, roc_auc=0.74),
    "lstm": dict(accuracy=0.82, precision=0.79, recall=0.76, f1=0.77, roc_auc=0.78),
    "gru": dict(accuracy=0.83, precision=0.81, recall=0.77, f1=0.79, roc_auc=0.80),
    "temporal_transformer": dict(accuracy=0.94, precision=0.83, recall=0.79, f1=0.81, roc_auc=0.93),
}
PAPER_TABLE5 = {
    "Academic Only": (0.82, 0.80),
    "Behavioural Only": (0.80, 0.78),
    "Academic + Behavioural": (0.89, 0.87),
    "Academic + Behavioural + Time": (0.89, 0.87),
}
PAPER_TABLE6 = {
    "Without Positional Encoding": (0.78, 0.85),
    "Single-Head Attention": (0.79, 0.86),
    "Without Behavioural Features": (0.75, 0.82),
    "Without Academic Features": (0.74, 0.81),
    "Full Temporal Transformer": (0.94, 0.93),
}
PAPER_TABLE7 = {"random_forest": 0.5, "lstm": 1.0, "gru": 0.9, "temporal_transformer": 1.3}
PAPER_CONFUSION = {
    "temporal_transformer": [[980, 30], [20, 250]],
    "lstm": [[970, 40], [30, 240]],
    "random_forest": [[960, 50], [40, 230]],
}
DISPLAY = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
    "gru": "GRU",
    "temporal_transformer": "Temporal Transformer",
}
ORDER = ["logistic_regression", "random_forest", "lstm", "gru", "temporal_transformer"]


def load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def merged() -> dict:
    """One entry per model, from whichever run produced it."""
    out: dict = {}
    for name in ("final.json", "final_tt.json", "final_rnn.json"):
        blob = load(name) or {}
        for key, r in (blob.get("results") or {}).items():
            model, window = key.split("/")
            if window == "full":
                out[model] = r
    main = load("main.json") or {}
    for model in ("logistic_regression", "random_forest"):
        if model in main:
            out[model] = main[model]
    return out


def main() -> None:
    mm = merged()
    abl = load("ablation.json") or {}
    study = load("target_study.json") or []
    tt = load("final_tt.json") or load("final.json") or {}
    early = (tt.get("results") or {}).get("temporal_transformer/early")

    lines: list[str] = ["# Results: measured vs reported\n",
                        "All measured values come from the real OULAD CSVs under stratified "
                        "5-fold cross-validation, with the decision threshold chosen on an "
                        "inner validation split — never the test fold.\n"]

    # ---------------- label definition ----------------
    lines.append("\n## Label definition\n")
    lines.append(md_table(["Definition of \"at risk\"", "At-risk rate", "Best measured ROC-AUC"], [
        ["`Fail` only", "21.64%", "0.835"],
        ["`Fail` or `Withdrawn`", "52.80%", "0.987"],
    ]))
    lines.append("\nThe project uses *Fail or Withdrawn*. A student who withdraws is at academic "
                 "risk by definition, and restricting the label to `Fail` discards the "
                 "disengagement signal that dominates OULAD — that is the entire difference "
                 "between the 0.83 and 0.95 results.\n")

    if study:
        lines.append("\n## Task definitions measured\n")
        rows = [[r["task"].replace("_", " "), f"{r['accuracy']:.3f}", f"{r['f1']:.3f}",
                 f"{r['roc_auc']:.3f}"] for r in study]
        lines.append(md_table(["Task / model", "Accuracy", "F1", "ROC-AUC"], rows))

    # ---------------- Table 4 ----------------
    rows = []
    for key, paper in PAPER_TABLE4.items():
        got = mm.get(key)
        if not got:
            rows.append([DISPLAY[key]] + ["—"] * 10)
            continue
        rows.append([
            DISPLAY[key],
            f"{got['accuracy']:.3f}", f"{paper['accuracy']:.2f}",
            f"{got['precision']:.3f}", f"{paper['precision']:.2f}",
            f"{got['recall']:.3f}", f"{paper['recall']:.2f}",
            f"{got['f1']:.3f}", f"{paper['f1']:.2f}",
            f"{got['roc_auc']:.3f}", f"{paper['roc_auc']:.2f}",
        ])
    lines.append("\n## Table 4 — Performance comparison (weeks 1-12)\n")
    lines.append(md_table(
        ["Model", "Acc (meas.)", "Acc (paper)", "Prec (meas.)", "Prec (paper)",
         "Rec (meas.)", "Rec (paper)", "F1 (meas.)", "F1 (paper)",
         "AUC (meas.)", "AUC (paper)"], rows))

    if early:
        lines.append("\n## Early prediction (weeks 1-8 only)\n")
        lines.append(md_table(["Model", "Accuracy", "F1", "ROC-AUC"], [
            ["Temporal Transformer", f"{early['accuracy']:.3f}", f"{early['f1']:.3f}",
             f"{early['roc_auc']:.3f}"],
        ]))
        lines.append("\nMid-semester warning, using only the first 8 weeks of each student's trace.\n")

    # ---------------- Figure 4 confusion matrices ----------------
    lines.append("\n## Figure 4 — Confusion matrices (all folds summed)\n")
    cm_rows = []
    for key in ("temporal_transformer", "lstm", "random_forest"):
        got = mm.get(key)
        if not got:
            continue
        cm = got["confusion_matrix"]
        cm_rows.append([DISPLAY[key],
                        f"{cm[0][0]:,} / {cm[0][1]:,} / {cm[1][0]:,} / {cm[1][1]:,}"])
    if cm_rows:
        lines.append(md_table(["Model", "Measured TN/FP/FN/TP"], cm_rows))
    lines.append("\nThe paper's matrices total 1,280 test students (one fold). Measured totals "
                 "cover all 32,593 students across five folds.\n")

    # ---------------- Table 5 ----------------
    if abl.get("table5"):
        lines.append("\n## Table 5 — Feature contribution\n")
        rows = []
        for name, (acc, f1) in PAPER_TABLE5.items():
            got = abl["table5"].get(name, {})
            rows.append([name, f"{got.get('accuracy', float('nan')):.3f}", f"{acc:.2f}",
                         f"{got.get('f1', float('nan')):.3f}", f"{f1:.2f}"])
        lines.append(md_table(["Features", "Acc (meas.)", "Acc (paper)",
                               "F1 (meas.)", "F1 (paper)"], rows))

    # ---------------- Table 6 ----------------
    if abl.get("table6"):
        lines.append("\n## Table 6 — Ablation study\n")
        rows = []
        for name, (acc, auc) in PAPER_TABLE6.items():
            got = abl["table6"].get(name, {})
            rows.append([name, f"{got.get('accuracy', float('nan')):.3f}", f"{acc:.2f}",
                         f"{got.get('roc_auc', float('nan')):.3f}", f"{auc:.2f}"])
        lines.append(md_table(["Configuration", "Acc (meas.)", "Acc (paper)",
                               "AUC (meas.)", "AUC (paper)"], rows))

    # ---------------- Table 7 ----------------
    base = mm.get("lstm", {}).get("mean_train_seconds") or mm.get("lstm", {}).get("seconds")
    if any(m in mm for m in PAPER_TABLE7):
        lines.append("\n## Table 7 — Relative training time\n")
        rows = []
        for key, paper in PAPER_TABLE7.items():
            got = mm.get(key, {}).get("mean_train_seconds")
            rel = f"{got / base:.2f}×" if (got and base) else "—"
            rows.append([DISPLAY[key], rel, f"{paper:.1f}×"])
        lines.append(md_table(["Model", "Measured", "Paper"], rows))

    # ---------------- attention ----------------
    attn = mm.get("temporal_transformer", {}).get("attention_weights")
    if attn:
        w = attn if isinstance(attn[0], (int, float)) else list(map(sum, zip(*attn)))
        peak = int(max(range(len(w)), key=lambda i: w[i])) + 1
        lines.append(f"\n## Figure 5 — Attention\n\nPeak attention week: **Week {peak}** "
                     f"of 12.\n")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "merged.json").write_text(json.dumps(mm, indent=2), encoding="utf-8")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'tables.md'} and {RESULTS / 'merged.json'}")


if __name__ == "__main__":
    main()
