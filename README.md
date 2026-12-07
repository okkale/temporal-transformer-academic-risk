# Temporal Transformer for Academic Risk Prediction (OULAD)

**Research Implementation & Interactive Analytics Dashboard**  
*Official repository for "Temporal Transformer for Academic Risk Prediction: A Longitudinal Analysis Using the OULAD Dataset" (Trupti Shinde & Omkar Kale)*

An attention-based **Temporal Transformer** framework for early student academic risk prediction across **32,593 student-course records** and **10.65M+ Virtual Learning Environment (VLE) interactions**. By fusing weekly academic, behavioural, and temporal traces into a unified sequence representation, the system predicts semester outcomes, identifies **Weeks 6-8** as the critical mid-semester intervention window via self-attention weights, and serves interactive risk predictions through a Flask web dashboard.

---

## Key Highlights

- **Full-Semester Performance (Weeks 1-12):** Achieved **94.93% Accuracy**, **95.06% F1-Score**, and **0.9868 ROC-AUC** under stratified 5-fold cross-validation, outperforming Logistic Regression, Random Forest, LSTM, and GRU baselines.
- **Early Warning Capability (Weeks 1-8):** Achieved **90.86% Accuracy**, **90.98% F1-Score**, and **0.9664 ROC-AUC** using only the first 8 weeks of semester data.
- **Low False-Positive Footprint:** Across all 5 folds (`N = 32,593`), the model identified **15,921 at-risk (TP)** and **15,018 not-at-risk (TN)** records with only **367 false positives** (2.4% false-positive rate among passing students).
- **Generalization & Leakage Audits:** Maintained a **0.18% train-validation AUC gap** (10x tighter than Random Forest's 1.88% gap) and passed a `StratifiedGroupKFold` repeat-student leakage audit (`Δ ROC-AUC = -0.0001`).
- **Interactive Flask Dashboard (`app.py`):** Provides cohort metrics, model comparison benchmarks, live student risk probability scoring, per-week attention heatmaps (Weeks 6-8 highlighted), and weekly learning trajectory plots.

---

## System Architecture

![Temporal Transformer Architecture](figures/figure1_architecture.png)

### Model & Training Configuration

| Parameter | Value |
| :--- | :--- |
| Input Sequence Tensor | `12 weeks × 18 features` (Min-Max scaled to `[0, 1]`) |
| Encoder Architecture | 4 Transformer layers, 8 attention heads (`d_model = 128`, `d_k = 16`) |
| Feed-Forward Network | 2-layer MLP (`128 → 256 → 128`), GELU, Residual + LayerNorm |
| Regularization | Dropout `0.2`, Attention dropout `0.1`, Gradient clipping (`norm = 1.0`) |
| Optimization | `AdamW` (`lr = 1e-3`, `weight_decay = 1e-3`), Batch size `256` |
| Loss & Schedule | `BCEWithLogitsLoss` (positive-class reweighted), `20` epochs, Early stopping (patience `6` on val AUC) |
| Validation & Thresholding | Stratified 5-fold CV (`22,163` train / `3,911` inner val / `6,519` test); F1-optimal threshold selected strictly on the inner validation split |

---

## Benchmark Results

### 1. Full-Semester Prediction (Weeks 1-12, Stratified 5-Fold CV)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 92.80% | 96.11% | 90.02% | 92.96% | 0.9776 |
| Random Forest | 93.64% | 96.75% | 91.01% | 93.79% | 0.9819 |
| LSTM (2-layer, 64 hidden) | 94.88% | 97.81% | 92.38% | 95.02% | 0.9862 |
| GRU (2-layer, 64 hidden) | 94.93% | 97.63% | 92.65% | 95.08% | 0.9861 |
| **Temporal Transformer** | **94.93%** | **97.75%** | **92.52%** | **95.06%** | **0.9868** |

### 2. Early Risk Prediction (Weeks 1-8 Only, N = 32,593)

| Model | Accuracy | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: |
| Logistic Regression | 89.20% | 89.40% | 0.9557 |
| Random Forest | 89.97% | 90.14% | 0.9624 |
| LSTM | 90.84% | 91.00% | 0.9671 |
| GRU | 90.90% | 91.05% | 0.9670 |
| **Temporal Transformer** | **90.86%** | **90.98%** | **0.9664** |

*On shorter 8-week windows, recurrent baselines match or edge out the Transformer by `≤ 0.0007` AUC due to sequential inductive bias, while the Transformer maintains >96.6% AUC alongside direct weekly attention interpretability.*

| Model Comparison | ROC Curves |
| :---: | :---: |
| ![Model Performance Comparison](figures/figure2_model_comparison.png) | ![ROC Curve Comparison](figures/figure3_roc_curves.png) |

**Confusion Matrices (5-Fold Summed, N = 32,593)**

![Confusion Matrix Comparison](figures/figure4_confusion_matrices.png)

---

## Engineering Validation: Generalization, Leakage & Compute

| Validation Audit | Key Finding |
| :--- | :--- |
| **Overfitting Check (Train vs. Val AUC)** | Temporal Transformer gap is **0.18%** (`0.9887` train vs. `0.9869` val; test `0.9868`) versus **1.88%** for Random Forest (which expands to **3.81%** on the 8-week task). |
| **Repeat-Student Leakage Check** | 3,538 of 28,785 unique students appear across multiple modules (18.34% test overlap). Re-running CV with `StratifiedGroupKFold` on `id_student` shifted Transformer AUC by **`-0.0001`** (`0.9868` to `0.9867`), confirming zero cross-module leakage. |
| **Compute vs. Interpretability Cost** | Single-CPU training averaged **411.2 s/fold** (`11.1x` LSTM at `37.1 s/fold`; `6.7x` GRU at `61.7 s/fold`), quantifying the compute overhead traded for self-attention interpretability. |

---

## Dataset & Engineered Features

**Dataset:** Open University Learning Analytics Dataset (OULAD): **32,593** student-course records (**28,785** distinct students), **22** courses, **7** modules, **173,912** assessment records, and **10,655,280** VLE interactions.

- **Target Label:** `0` = Not At-Risk (`Pass` or `Distinction`); `1` = At-Risk (`Fail` or `Withdrawn`, representing **52.80%** / `17,208` records). Including withdrawals captures the disengagement signal that dominates OULAD.
- **Academic Features (6):** Assignment scores, assessment grades, quiz performance, completion rate, week-over-week grade slope, failed assessments (`< 40%`).
- **Behavioural Features (6):** Weekly LMS login days, unique VLE sites accessed, forum participation (`forumng` clicks), total learning material clicks, active sessions, clicks per active day.
- **Temporal Features (6):** Week index (`1-12`), time since last login, submission delay (days past deadline), weekly engagement gradient, 3-week rolling activity mean, consecutive inactive weeks.

### Feature Fusion & Ablation Highlights (6,400-Student Cohort, 15 Epochs)

| Feature Set | Accuracy | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: |
| Behavioural Only | 91.34% | 91.46% | 0.9576 |
| Academic Only | 92.61% | 92.74% | 0.9713 |
| Academic + Behavioural | 93.30% | 93.42% | 0.9757 |
| **Academic + Behavioural + Temporal** | **93.42%** | **93.57%** | **0.9797** |

Multi-head attention outperformed single-head attention (`+0.19%` AUC), while dropping academic (`-2.19%` AUC) or behavioural (`-0.31%` AUC) features degraded performance.

---

## Attention Interpretability & Interactive Dashboard

- **Full Semester (Weeks 1-12):** Final-layer attention dips at Week 3 (`0.053`) and climbs monotonically to a peak at **Week 12 (`0.162`)**, with **23.5%** of attention mass in **Weeks 6-8** and **36.4%** in **Weeks 10-12**.
- **Early Prediction (Weeks 1-8):** Peak attention shifts to **Week 8 (`0.212`)**, with **Weeks 6-8** concentrating **51.8%** of total attention mass, highlighting mid-semester as the last practical intervention window.
- **Flask Risk Analytics Dashboard (`app.py` + `templates/`):** Serves the exported inference artifact (`src/predict.py`) to inspect cohort benchmarks, score individual student trajectories, and visualize per-week attention weights in real time.

![Weekly Attention Weights Across Semester](figures/figure5_attention_weights.png)

---

## Repository Structure

```text
.
├── app.py                   # Interactive Flask dashboard for student risk scoring & attention inspection
├── run_all.py               # End-to-end experiment orchestration script
├── templates/               # HTML templates for the Flask analytics dashboard
├── src/
│   ├── download.py          # OULAD dataset ingestion pipeline
│   ├── eda.py               # Exploratory analysis & cohort diagnostics
│   ├── target_study.py      # Target definition analysis (Fail vs. Fail/Withdrawn)
│   ├── preprocess.py        # Weekly aggregation, 18-feature engineering, encoding & scaling
│   ├── models.py            # TemporalTransformer, LSTM, GRU, Logistic Regression & Random Forest
│   ├── train.py             # Stratified 5-fold CV training & inner-validation thresholding
│   ├── ablation.py          # Feature contribution & architectural ablation benchmarks
│   ├── final_results.py     # Full-cohort evaluation, grouped leakage audit & regularization runs
│   ├── plots.py             # Evaluation plots and weekly attention visualizations
│   ├── report.py            # Automated metric aggregation and summary tables
│   └── predict.py           # Trained inference artifact export for the dashboard
├── figures/                 # Architecture, ROC, confusion matrix, and attention figures
├── results/                 # Serialized benchmark JSON metrics & summary tables
├── requirements.txt         # Python dependencies
└── README.md
```

---

## Usage & Copyright Notice

**© 2026 Omkar Kale. All Rights Reserved.**

This repository is published strictly for **academic verification and technical portfolio review** accompanying our research manuscript. Copying, modifying, redistributing, or replicating this codebase, pipeline, dashboard, or figures, in whole or in part, for academic submissions or commercial use is prohibited without prior written permission from the authors.

---

## Citation

If you reference this framework or findings, please cite:

```bibtex
@misc{shinde2026temporaltransformer,
  title  = {Temporal Transformer for Academic Risk Prediction: A Longitudinal Analysis Using the OULAD Dataset},
  author = { Kale Omkar},
  year   = {2026},
  note   = {Research Manuscript}
}
```
