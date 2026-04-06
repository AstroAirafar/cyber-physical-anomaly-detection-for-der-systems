# Cyber-Physical Anomaly Detection for DER Systems

📎 [Kaggle Notebook](https://www.kaggle.com/astroairafar/cyber-physical-anomaly-detection-for-der-systems)

## Problem

Predict binary anomaly labels (Label ∈ {0, 1}) for DER telemetry rows. The goal is to detect cyber-physical abnormal behavior in distributed energy resources where misses are costly. Competition metric is **F2 (beta=2)**, which weights recall twice as heavily as precision.

## Results

| Stage                  | Private LB | Public LB | Notes                                      |
|------------------------|------------|-----------|--------------------------------------------|
| Single-model baseline  | 0.91146    | 0.91119   | No CV, manual threshold                    |
| 5-fold CV baseline     | 0.91159    | 0.91126   | OOF threshold sweep added                  |
| **Final pipeline**     | **0.91189**| **0.91149**| Routed dual-LGB + deterministic rules      |

## Approach

### Data Processing
- Raw train/test CSV ingestion via Polars lazy scanning.
- Schema sanitization — bracket characters in column names replaced.
- Removal of 100%-null, constant, and string columns.

### Feature Engineering — 28 Features
- **Capacity-normalized ratios:** `W_over_WMax`, `VA_over_VAMax`, `Var_over_VarMax*`, `W_over_VA`, `WMax_over_VAMax`, `W_over_VAMax`
- **Constraint violation features:** `W_exceeds_WMax`, `VA_exceeds_VAMax`, `W_minus_WMax`, `W_minus_WMax_pct`
- **IEEE 1547 compliance residuals:** `dev_ESHz*`, `dev_ESV*`, `dev_ESDlyTms`, `dev_W*`, `compliance_score`, `n_deviant`
- **Log transforms:** `log_WMax`, `log_W`, `log_VAMax`, `log_VA`
- **Regime indicators:** `is_small_system` (WMax ≤ 12k), `is_large_system` (WMax > 55k)

### Model Architecture
- **LightGBM-only** stack.
- Two-model routed setup:
  - Small-system model (WMax ≤ 12,000) — Optuna-tuned hyperparameters, GPU.
  - Full model — manually tuned, CPU — used for Group 20k and Group B scoring.
- Deterministic routing for Group A (WMax ∈ {14k, 16k, 18k}) and string-rule slices (SN/Md exact-value masks) — both assigned Label=1.

### Validation
- 5-fold StratifiedKFold for both model stages.
- Out-of-fold (OOF) predictions used for threshold selection.
- F2 threshold sweep over [0.05, 0.95] at step 0.005.
- THRESHOLD_SMALL learned from small-branch OOF (≈ 0.145); THRESHOLD_LARGE fixed at 0.05.

## Pipeline

```
Raw CSV
  └─ Polars lazy scan → schema sanitize → drop null/constant/string cols
       └─ Build WMax + SN/Md masks (5 subgroups)
            └─ add_features() → 28 engineered columns
                 ├─ Train small LightGBM 5-fold (WMax ≤ 12k, GPU, Optuna params)
                 └─ Train full LightGBM 5-fold (all rows, CPU)
                      └─ OOF threshold policy (F2 sweep)
                           └─ Route inference by subgroup
                                └─ submission.csv (Id, Label)
```

## Repository Structure

```
├── README.md
├── cyber-physical-anomaly-detection-for-der-systems.ipynb
├── RESULTS.md
├── RUN_INSTRUCTIONS.md
├── experiments_table.csv
└── docs/
    ├── PROJECT_STRUCTURE.md
    ├── experiment_timeline.md
    ├── final_pipeline_breakdown.md
    ├── kept_vs_removed.md
    └── technical_audit.md
```

## Reproducibility

1. Install dependencies — see `RUN_INSTRUCTIONS.md`.
2. Attach the competition dataset on Kaggle.
3. Run all cells in `cyber-physical-anomaly-detection-for-der-systems.ipynb`.
4. Collect `submission.csv` from `/kaggle/working/`.

## License

Code: [Apache 2.0](https://opensource.org/license/apache-2-0)  
Data: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — competition data terms apply; data files are not included in this repository.
