# Final Pipeline Breakdown

Reference notebook: `cyber-physical-anomaly-detection-for-der-systems.ipynb`

---

## 1. Feature Engineering — 28 Engineered Columns

All features are constructed in `add_features(df)`. They fall into six groups:

### A. Capacity-Utilization Ratios
- `W_over_WMax`
- `VA_over_VAMax`
- `Var_over_VarMaxAbs`
- `Var_over_VarMaxInj`
- `W_over_VA`
- `W_over_VAMax`
- `WMax_over_VAMax`

These convert absolute magnitudes into normalized operating regimes, removing confounding from heterogeneous DER capacities and making violations comparable across units.

### B. Limit and Constraint Violation Features
- `W_minus_WMax`
- `W_minus_WMax_pct`
- `W_exceeds_WMax`
- `VA_exceeds_VAMax`

Direct proxies for physically implausible or stressed states. Overshoot against configured maxima is a high-information anomaly indicator in DER telemetry.

### C. Log-Scale Transforms
- `log_WMax`
- `log_W`
- `log_VAMax`
- `log_VA`

Compress heavy-tailed power distributions and stabilize tree splits across wide operating ranges.

### D. IEEE 1547 Compliance Deviation Features
- `dev_ESHzHi`
- `dev_ESHzLo`
- `dev_ESVHi`
- `dev_ESVLo`
- `dev_ESDlyTms`
- `dev_WOvrExtPF`
- `dev_WUndExtPF`
- `dev_WMaxOvrExt`
- `dev_WMaxUndExt`
- `compliance_score`
- `n_deviant`

Encode row-local distance from nominal DER settings and aggregate policy inconsistency into a single representation. These features were introduced in Stage 4 and retained through all subsequent stages.

### E. System-Regime Indicators
- `is_small_system` (WMax ≤ 12,000)
- `is_large_system` (WMax > 55,000)

Provide explicit regime priors to the full model, reducing the implicit burden on tree depth to discover global operating modes.

### F. Implementation Details
- All ratio denominators are clipped (`clip(lower=1)`) to prevent division by zero.
- All features are cast to `float32`.
- Missing columns are handled with zero-safe defaults to ensure consistent train/test construction.

---

## 2. Model Architecture

**Model family:** LightGBM only. No XGBoost, CatBoost, or calibration layers.

### Small-System Model
- Trained on rows with WMax ≤ 12,000.
- 5-fold StratifiedKFold.
- Optuna-derived hyperparameters:

| Parameter | Value |
|---|---|
| `num_leaves` | 192 |
| `max_depth` | 8 |
| `min_data_in_leaf` | 59 |
| `learning_rate` | 0.0692513 |
| `feature_fraction` | 0.6045823 |
| `bagging_fraction` | 0.9526908 |
| `bagging_freq` | 5 |
| `lambda_l1` | 1.9790787 |
| `lambda_l2` | 1.8769524 |
| `device` | gpu |

### Full Model (Large-Branch Scoring)
- Trained on the full training dataset.
- 5-fold StratifiedKFold.
- Manually tuned parameters:

| Parameter | Value |
|---|---|
| `num_leaves` | 63 |
| `max_depth` | 6 |
| `min_data_in_leaf` | 100 |
| `learning_rate` | 0.05 |
| `feature_fraction` | 0.7 |
| `bagging_fraction` | 0.8 |
| `bagging_freq` | 5 |
| `lambda_l1` | 1.0 |
| `lambda_l2` | 5.0 |
| `device` | cpu |

### Ensemble Strategy
No cross-family ensemble. Routing constitutes the ensemble:
- Deterministic rules applied to Group A and string-rule slices.
- Probabilistic LightGBM predictions with subgroup-specific thresholds for small, Group 20k, and Group B.

---

## 3. Data Segmentation and Routing

Routing is fully determined before model thresholds are applied.

### Train-Side Masks
| Mask | Definition |
|---|---|
| `small_mask` | WMax ≤ 12,000 |
| `large_mask` | complement of `small_mask` |
| `group_a_mask` | WMax ∈ {14000, 16000, 18000} |
| `group_20k_mask` | WMax == 20,000 |
| `rule_sn_mask` | SN == `1100058974.0` or SN == `None` |
| `rule_md_mask` | Md == `DER Simulator` and WMax > 12,000 |
| `rule_md_null` | Md == `None` and WMax > 12,000 |
| `string_rule_mask` | union of `rule_sn_mask`, `rule_md_mask`, `rule_md_null` |
| `group_b_mask` | `large_mask` minus Group A, Group 20k, and string-rule rows |

### Inference Routing Logic
1. Small rows → small-model probability threshold (`THRESHOLD_SMALL`).
2. Group A rows → forced Label=1.
3. String-rule rows → forced Label=1.
4. Group 20k rows (excluding string-rule overlap) → full-model threshold (`THRESHOLD_LARGE`).
5. Group B rows → full-model threshold (`THRESHOLD_LARGE`).

---

## 4. Validation Strategy and Threshold Optimization

### CV Method
- StratifiedKFold with `n_splits=5` for both model stages.
- OOF predictions computed fold-wise.

### Threshold Optimization
- `f2_score(y_true, y_prob, threshold)` with `beta=2`.
- `find_best_threshold()` sweeps [0.05, 0.95] at step 0.005.
- `THRESHOLD_SMALL` = `bt_small` learned from small-branch OOF (≈ 0.145).
- `THRESHOLD_LARGE` = 0.05, fixed for Group 20k and Group B.

OOF threshold selection reduces in-fold optimism and aligns the decision policy to the competition metric. Thresholding is applied after routing so each subgroup retains independent decision boundary semantics.

---

## 5. Techniques Not Present in Final

The following were tested in prior stages and not carried into the final architecture:

- XGBoost branch models
- CatBoost branch models
- Isotonic calibration
- Multi-model blending weights
- Aggressive Group B probability/label forcing
