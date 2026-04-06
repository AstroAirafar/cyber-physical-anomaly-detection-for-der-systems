# Results

## Score Progression

| Stage | Notebook | Private LB | Public LB |
|---|---|---|---|
| Baseline | `der-anomaly-v1-baseline` | 0.91146 | 0.91119 |
| CV baseline | `01-baseline-cv` | 0.91159 | 0.91126 |
| **Final pipeline** | `cyber-physical-anomaly-detection-final` | **0.91189** | **0.91149** |

The **cyber-physical-anomaly-detection-for-der-systems** notebook is a cleaned and well-structured version of **cyber-physical-anomaly-detection-final**.


## Experiment Summary

| # | Experiment | Kept | Score / Outcome |
|---|---|---|---|
| 1 | Single LightGBM, manual threshold | No | 0.91119 public LB |
| 2 | 5-fold CV + OOF F2 threshold sweep | Yes | 0.91126 public LB |
| 3 | WMax-based small vs large split | Yes | Central architectural pivot |
| 4 | Optuna hyperparameter search — small branch | Yes | Tuned params retained in final |
| 5 | Group A deterministic rule (WMax ∈ {14k/16k/18k}) | Yes | High-confidence forced routing |
| 6 | String-rule masks (SN/Md exact values) | Yes | Deterministic anomaly routing |
| 7 | Broad feature expansion (GridV/PF/phase aggregates) | No | Low signal-to-noise |
| 8 | XGBoost branch ensemble | No | Complexity without durable gain |
| 9 | CatBoost + LGB + XGB tri-model blend | No | Overfit risk; not retained |
| 10 | Isotonic calibration | No | Not retained in final stack |
| 11 | Aggressive Group B probability forcing | No | Brittle under distribution shift |
| 12 | Multi-notebook artifact chain | No | Replaced by monolithic execution |

Full experiment details with per-row outcomes are in `experiments_table.csv`.

## What Worked

- WMax segmentation into 5 subgroups: small (≤12k), Group A (14/16/18k), Group 20k, string-rule rows, Group B.
- Deterministic Label=1 assignment for Group A and string-rule slices.
- Physics-aligned engineered features: capacity utilization ratios, constraint violation indicators, IEEE 1547 compliance residuals.
- OOF-based F2 threshold optimization for the small-system branch.
- Monolithic raw-to-submission execution for reproducibility.

## What Was Not Retained

- Single global model without subgroup decomposition.
- Broad feature expansion beyond the core 28-feature set.
- XGBoost and CatBoost branch models.
- Isotonic calibration and heuristic label overrides.
- Multi-notebook artifact-dependent pipeline.

## Final Architecture Summary

- 28 engineered features centered on physics and compliance signal.
- Two LightGBM stages: Optuna-tuned small-system model (GPU) and full-data model (CPU).
- Rule-based and threshold-based routing across 5 subgroups.
- 5-fold stratified CV with OOF threshold selection optimized for F2 (beta=2).
