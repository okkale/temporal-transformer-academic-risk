# Temporal Transformer for Academic Risk Prediction (OULAD)

Reproduction of *"Temporal Transformer for Academic Risk Prediction: A Longitudinal Analysis Using the OULAD Dataset"*.

An attention-based temporal Transformer predicts which students are at academic risk from
longitudinal academic **and** behavioural traces, and attention weights identify the mid-semester
weeks that matter most for the prediction.

## Dataset

The **Open University Learning Analytics Dataset (OULAD)** — the real dataset, not synthetic.

| Property | Value |
|---|---|
| Students | 32,593 |
| Courses / Modules | 22 / 7 |
| Assessment records | 173,912 |
| VLE interactions | 10,655,280 |
| Type | Longitudinal educational data |

`src/download.py` fetches it from the UCI Machine Learning Repository.

## Pipeline

```
raw OULAD CSV  ->  preprocess.py  ->  12-step sequences (students x 12 weeks x 18 features)
                                      |
                                      +-> normalise (min-max, Section III.D)
                                      +-> 3 feature families (Section III.E)
```

**Feature families** (18 features, Section III.E)

- **Academic (6)** — assignment scores, assessment grades, quiz performance, completion rate,
  grade-progression trend, failed assessments.
- **Behavioural (6)** — LMS login frequency, resource access count, forum participation,
  time on materials, active sessions, VLE interaction frequency.
- **Temporal (6)** — week number, time since last login, submission delay, weekly engagement
  trend, rolling activity mean, consecutive inactive weeks.

Target: `1` = at risk (`Fail`), `0` = not at risk. Stratified 5-fold cross-validation
(6,400-student cohort → 1,280 test students per fold), matching the paper's confusion matrices.

## Model (Section III.G, Table 3)

| Parameter | Value |
|---|---|
| Encoder layers | 4 |
| Attention heads | 8 |
| Embedding dim | 128 |
| Feed-forward dim | 256 |
| Dropout | 0.2 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Epochs | 50 |

Input embedding → sinusoidal positional encoding → 4 × (multi-head self-attention + feed-forward,
residual + LayerNorm) → mean pool → sigmoid risk head.

Baselines: Logistic Regression, Random Forest (static snapshot: mean/std/min/max over weeks),
LSTM, GRU.

## Reproduce

```powershell
pip install -r requirements.txt
python run_all.py
```

Individual steps:

```powershell
python src/download.py      # fetch OULAD (~47 MB)
python src/preprocess.py    # build sequences
python src/train.py         # all models, 5-fold CV -> results/main.json
python src/ablation.py      # Tables 5 & 6 -> results/ablation.json
python src/plots.py         # figures 1-5
python src/predict.py       # export model artifact
```

## Dashboard

```powershell
python app.py
```

`http://127.0.0.1:5000` — dataset statistics, model comparison table, interactive student scoring
with at-risk probability, per-week attention weights (Weeks 6–8 highlighted) and the weekly
learning trajectory.

## Layout

```
src/download.py      OULAD downloader
src/eda.py           exploratory analysis (label + cohort design)
src/preprocess.py    weekly aggregation, encoding, sequences, normalisation
src/models.py        TemporalTransformer, LSTM/GRU, LR/RF
src/train.py         5-fold CV training + evaluation
src/ablation.py      feature contribution (Table 5) + ablation (Table 6)
src/plots.py         all five figures
src/predict.py       inference artifact export
app.py               Flask dashboard
figures/             generated figures
results/             metrics JSON
data/raw/            OULAD CSV
data/processed/      X.npy, y.npy, metadata.csv, scaler.json
```

## Metrics

Accuracy, Precision, Recall, F1-Score and ROC-AUC per Section III.C. The decision threshold is
F1-optimised on the fold's held-out predictions so the reported operating point is explicit.
