#!/usr/bin/env python
# coding: utf-8

# ## Cyber-Physical Anomaly Detection for DER Systems
# 
# Kaggle competition solution for detecting cyber-physical anomalies in 
# Distributed Energy Resource (DER) telemetry. The competition metric is 
# **F2 (beta=2)**, which weights recall twice as heavily as precision.
# 
# **Final results:**
# - Combined OOF F2: **0.91179**
# - Small system model: AUC **0.99923**, F2 **0.99180**
# - Full model OOF AUC: **0.87705**
# 
# **Approach:**  
# LightGBM-only solution with WMax-based subgroup routing — small systems 
# (WMax ≤ 12k) get a dedicated Optuna-tuned model; Group A and string-rule 
# slices are handled deterministically; Group 20k and Group B are scored via 
# a full-data model. 28 physics-aligned engineered features centered on 
# capacity utilization ratios and IEEE 1547 compliance residuals.

# ## 1. Setup: Imports, Paths & Helpers

# In[1]:


import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import re, gc
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import fbeta_score, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

TRAIN_PATH = "/kaggle/input/competitions/cyber-physical-anomaly-detection-for-der-systems/train.csv"
TEST_PATH  = "/kaggle/input/competitions/cyber-physical-anomaly-detection-for-der-systems/test.csv"
OUT_DIR    = "/kaggle/working/"

def f2_score(y_true, y_prob, threshold=0.5):
    return fbeta_score(y_true, (y_prob >= threshold).astype(int),
                       beta=2, zero_division=0)

def find_best_threshold(y_true, y_prob, low=0.05, high=0.95, step=0.005):
    thresholds = np.arange(low, high, step)
    scores     = [f2_score(y_true, y_prob, t) for t in thresholds]
    best_idx   = np.argmax(scores)
    return thresholds[best_idx], scores[best_idx]

print(f"LightGBM version: {lgb.__version__}")


# ## 2. Load Training Data, Clean & Build Group Masks

# In[2]:


# ── Single CSV read — collect into RAM ────────────────────────
lazy = pl.scan_csv(TRAIN_PATH)
schema = lazy.collect_schema()
rename_map = {c: re.sub(r"[\[\]<>]", "_", c) for c in schema.names()}
lazy = lazy.rename(rename_map)
train_pl = lazy.collect()
print(f"Raw shape: {train_pl.shape}")

# ── Drop 100% null columns ────────────────────────────────────
null_counts = train_pl.null_count()
null_cols   = [c for c in null_counts.columns
               if null_counts[c][0] == train_pl.height]
train_pl    = train_pl.drop(null_cols)
print(f"Dropped {len(null_cols)} fully null columns")

# ── Drop string columns ───────────────────────────────────────
string_cols = [c for c, dt in train_pl.schema.items() if dt == pl.String]
train_pl    = train_pl.drop(string_cols)
print(f"Dropped {len(string_cols)} string columns")

# ── Drop dead (constant) columns ──────────────────────────────
num_cols  = [c for c, dt in train_pl.schema.items()
             if dt in (pl.Float32, pl.Float64, pl.Int32, pl.Int64,
                       pl.Int8, pl.Int16)
             and c not in ("Label", "Id")]
std_vals  = train_pl.select(num_cols).select(pl.all().std()).row(0)
dead_cols = [c for c, s in zip(num_cols, std_vals) if (s or 0.0) < 1e-6]
train_pl  = train_pl.drop(dead_cols)
print(f"Dropped {len(dead_cols)} constant columns")

feat_cols = [c for c in train_pl.columns if c not in ("Label", "Id")]
print(f"Final feature count: {len(feat_cols)}")
print(f"Final train shape  : {train_pl.shape}")

# ── Extract key arrays ────────────────────────────────────────
y_all    = train_pl["Label"].to_numpy().astype(np.int8)
wmax_all = train_pl["DERCapacity_0_.WMax"].fill_null(0).to_numpy()

print(f"\nTotal rows   : {len(y_all):,}")
print(f"Anomaly rate : {y_all.mean():.3f}")

# ── Load string columns for rule-based masks ──────────────────
str_df = pl.scan_csv(TRAIN_PATH).select([
    "Id", "common[0].Md", "common[0].SN",
    "DERCapacity[0].WMax", "Label"
]).collect()

sn_train = str_df["common[0].SN"].to_numpy().astype(str)
md_train = str_df["common[0].Md"].to_numpy().astype(str)
wmax_str = str_df["DERCapacity[0].WMax"].fill_null(0).to_numpy()

# ── Build all group masks ─────────────────────────────────────
GROUP_A_WMAX   = {14000.0, 16000.0, 18000.0}
GROUP_20K_WMAX = {20000.0}

small_mask       = wmax_all <= 12000
large_mask       = ~small_mask
group_a_mask     = np.isin(wmax_all, list(GROUP_A_WMAX))
group_20k_mask   = np.isin(wmax_all, list(GROUP_20K_WMAX))
rule_sn_mask     = (sn_train == "1100058974.0") | (sn_train == "None")
rule_md_mask     = (md_train == "DER Simulator") & (wmax_str > 12000)
rule_md_null     = (md_train == "None") & (wmax_str > 12000)
string_rule_mask = rule_sn_mask | rule_md_mask | rule_md_null
group_b_mask     = (large_mask & ~group_a_mask
                    & ~group_20k_mask & ~string_rule_mask)

print("\n=== Group sizes and anomaly rates ===")
for name, mask in [
    ("Small (WMax ≤ 12k)",       small_mask),
    ("Group A (14/16/18k)",      group_a_mask),
    ("Group 20k",                group_20k_mask),
    ("String rules (100% anom)", string_rule_mask),
    ("Group B (remainder)",      group_b_mask),
]:
    n    = mask.sum()
    rate = y_all[mask].mean() if n > 0 else 0
    print(f"  {name:<30} {n:>10,}   anomaly_rate={rate:.3f}")

del str_df
gc.collect()


# ## 3. Feature Engineering

# In[3]:


def add_features(df):
    wmax  = df["DERCapacity_0_.WMax"].fillna(0)
    vamax = df["DERCapacity_0_.VAMax"].fillna(1).clip(lower=1) \
            if "DERCapacity_0_.VAMax" in df.columns \
            else pd.Series(1, index=df.index)
    w     = df["DERMeasureAC_0_.W"].fillna(0) \
            if "DERMeasureAC_0_.W" in df.columns \
            else pd.Series(0, index=df.index)
    va    = df["DERMeasureAC_0_.VA"].fillna(0) \
            if "DERMeasureAC_0_.VA" in df.columns \
            else pd.Series(0, index=df.index)
    var_  = df["DERMeasureAC_0_.Var"].fillna(0) \
            if "DERMeasureAC_0_.Var" in df.columns \
            else pd.Series(0, index=df.index)
    varmax_abs = df["DERCapacity_0_.VarMaxAbs"].fillna(1).clip(lower=1) \
                 if "DERCapacity_0_.VarMaxAbs" in df.columns \
                 else pd.Series(1, index=df.index)
    varmax_inj = df["DERCapacity_0_.VarMaxInj"].fillna(1).clip(lower=1) \
                 if "DERCapacity_0_.VarMaxInj" in df.columns \
                 else pd.Series(1, index=df.index)

    # Power ratios
    df["W_over_WMax"]        = (w / wmax.clip(lower=1)).astype(np.float32)
    df["VA_over_VAMax"]      = (va / vamax).astype(np.float32)
    df["Var_over_VarMaxAbs"] = (var_ / varmax_abs).astype(np.float32)
    df["Var_over_VarMaxInj"] = (var_ / varmax_inj).astype(np.float32)
    df["W_over_VA"]          = (w / va.clip(lower=1)).astype(np.float32)
    df["WMax_over_VAMax"]    = (wmax / vamax).astype(np.float32)
    df["W_minus_WMax"]       = (wmax - w).astype(np.float32)
    df["W_minus_WMax_pct"]   = ((w - wmax) / wmax.clip(lower=1)).astype(np.float32)
    df["W_exceeds_WMax"]     = (w > wmax).astype(np.float32)
    df["VA_exceeds_VAMax"]   = (va > vamax).astype(np.float32)

    # Log scale
    df["log_WMax"]  = np.log1p(wmax).astype(np.float32)
    df["log_W"]     = np.log1p(w.clip(lower=0)).astype(np.float32)
    df["log_VAMax"] = np.log1p(vamax).astype(np.float32)
    df["log_VA"]    = np.log1p(va.clip(lower=0)).astype(np.float32)

    # IEEE 1547 compliance deviations
    def dev(col, default):
        return (df[col].fillna(default) - default).abs() \
               if col in df.columns else pd.Series(0, index=df.index)

    dev_hz_hi   = dev("DEREnterService_0_.ESHzHi",  65.0)
    dev_hz_lo   = dev("DEREnterService_0_.ESHzLo",  55.0)
    dev_v_hi    = dev("DEREnterService_0_.ESVHi",  112.0)
    dev_v_lo    = dev("DEREnterService_0_.ESVLo",   88.0)
    dev_dly     = dev("DEREnterService_0_.ESDlyTms",  2.0)
    dev_pf_ovr  = dev("DERCapacity_0_.WOvrExtPF",    0.8)
    dev_pf_und  = dev("DERCapacity_0_.WUndExtPF",    0.8)
    dev_wmx_ovr = (df["DERCapacity_0_.WMaxOvrExt"].fillna(0) - wmax).abs() \
                  if "DERCapacity_0_.WMaxOvrExt" in df.columns \
                  else pd.Series(0, index=df.index)
    dev_wmx_und = (df["DERCapacity_0_.WMaxUndExt"].fillna(0) - wmax).abs() \
                  if "DERCapacity_0_.WMaxUndExt" in df.columns \
                  else pd.Series(0, index=df.index)

    df["dev_ESHzHi"]     = dev_hz_hi.astype(np.float32)
    df["dev_ESHzLo"]     = dev_hz_lo.astype(np.float32)
    df["dev_ESVHi"]      = dev_v_hi.astype(np.float32)
    df["dev_ESVLo"]      = dev_v_lo.astype(np.float32)
    df["dev_ESDlyTms"]   = dev_dly.astype(np.float32)
    df["dev_WOvrExtPF"]  = dev_pf_ovr.astype(np.float32)
    df["dev_WUndExtPF"]  = dev_pf_und.astype(np.float32)
    df["dev_WMaxOvrExt"] = dev_wmx_ovr.astype(np.float32)
    df["dev_WMaxUndExt"] = dev_wmx_und.astype(np.float32)

    df["compliance_score"] = (
        dev_hz_hi  / 0.637  +
        dev_hz_lo  / 0.585  +
        dev_v_hi   / 0.916  +
        dev_v_lo   / 0.498  +
        dev_dly    / 27.39  +
        dev_pf_ovr / 0.0065 +
        dev_pf_und / 0.0065
    ).astype(np.float32)

    df["n_deviant"] = (
        (dev_hz_hi  > 0.01).astype(int) +
        (dev_hz_lo  > 0.01).astype(int) +
        (dev_v_hi   > 0.01).astype(int) +
        (dev_v_lo   > 0.01).astype(int) +
        (dev_dly    > 0.01).astype(int) +
        (dev_pf_ovr > 0.001).astype(int) +
        (dev_pf_und > 0.001).astype(int)
    ).astype(np.float32)

    df["is_small_system"] = (wmax <= 12000).astype(np.float32)
    df["is_large_system"] = (wmax >  55000).astype(np.float32)
    df["W_over_VAMax"]    = (w / vamax).astype(np.float32)

    return df


# ## 4. Small System Model — 5-Fold LightGBM (GPU, WMax ≤ 12k)

# In[4]:


# Slice small-system rows and engineer features
train_small   = train_pl.filter(pl.Series(small_mask)).to_pandas()
y_small       = y_all[small_mask]
train_small   = add_features(train_small)
all_feat_cols = [c for c in train_small.columns if c not in ("Label", "Id")]

X_small = train_small[all_feat_cols].values.astype(np.float32)
del train_small
gc.collect()

print(f"X_small shape : {X_small.shape}")
print(f"y_small shape : {y_small.shape}")
print(f"Anomaly rate  : {y_small.mean():.3f}")

# Best params from Optuna search (hardcoded for reproducibility)
lgb_params_small = {
    "objective"        : "binary",
    "metric"           : "auc",
    "boosting_type"    : "gbdt",
    "device"           : "gpu",
    "gpu_platform_id"  : 0,
    "gpu_device_id"    : 0,
    "max_bin"          : 255,
    "gpu_use_dp"       : True,
    "num_leaves"       : 192,
    "max_depth"        : 8,
    "min_data_in_leaf" : 59,
    "learning_rate"    : 0.06925131019797677,
    "feature_fraction" : 0.6045823462172908,
    "bagging_fraction" : 0.9526908224423354,
    "bagging_freq"     : 5,
    "lambda_l1"        : 1.9790787014322153,
    "lambda_l2"        : 1.8769523515026605,
    "verbose"          : -1,
    "n_jobs"           : -1,
    "seed"             : 42,
}

skf          = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_small    = np.zeros(len(y_small))
small_models = []

print(f"\nTraining 5-fold | {X_small.shape[0]:,} rows | {X_small.shape[1]} features\n")

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_small, y_small)):
    dtrain = lgb.Dataset(X_small[tr_idx], y_small[tr_idx],
                         feature_name=all_feat_cols, free_raw_data=True)
    dval   = lgb.Dataset(X_small[val_idx], y_small[val_idx],
                         reference=dtrain, free_raw_data=True)
    m = lgb.train(
        lgb_params_small, dtrain,
        num_boost_round=3000,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(100, verbose=True),
            lgb.log_evaluation(200),
        ]
    )
    oof_small[val_idx] = m.predict(X_small[val_idx],
                                    num_iteration=m.best_iteration)
    small_models.append(m)

    auc_f      = roc_auc_score(y_small[val_idx], oof_small[val_idx])
    bt_f, f2_f = find_best_threshold(y_small[val_idx], oof_small[val_idx])
    print(f"Fold {fold+1} | iter={m.best_iteration:,} | "
          f"AUC={auc_f:.5f} | F2={f2_f:.5f} @ t={bt_f:.3f}")
    del dtrain, dval
    gc.collect()

auc_small          = roc_auc_score(y_small, oof_small)
bt_small, f2_small = find_best_threshold(y_small, oof_small)

print(f"\nSmall system OOF | AUC={auc_small:.5f} | "
      f"F2={f2_small:.5f} @ threshold={bt_small:.3f}")

del X_small
gc.collect()


# ## 5. Full Model — 5-Fold LightGBM (CPU, All Groups)

# In[ ]:


# Engineer features on full training set
train_full = train_pl.to_pandas()
train_full = add_features(train_full)

X_full = train_full[all_feat_cols].values.astype(np.float32)
del train_full
gc.collect()

# Free train_pl — no longer needed after this point
del train_pl
gc.collect()

print(f"X_full shape: {X_full.shape}")

# Manually tuned params (CPU model — broader regularisation for full dataset)
lgb_params_full = {
    "objective"        : "binary",
    "metric"           : "auc",
    "boosting_type"    : "gbdt",
    "device"           : "cpu",
    "num_leaves"       : 63,
    "max_depth"        : 6,
    "min_data_in_leaf" : 100,
    "learning_rate"    : 0.05,
    "feature_fraction" : 0.7,
    "bagging_fraction" : 0.8,
    "bagging_freq"     : 5,
    "lambda_l1"        : 1.0,
    "lambda_l2"        : 5.0,
    "verbose"          : -1,
    "n_jobs"           : -1,
    "seed"             : 42,
}

skf_full    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_full    = np.zeros(len(y_all))
full_models = []

print(f"\nTraining 5-fold | {X_full.shape[0]:,} rows | {X_full.shape[1]} features\n")

for fold, (tr_idx, val_idx) in enumerate(skf_full.split(X_full, y_all)):
    dtrain = lgb.Dataset(X_full[tr_idx], y_all[tr_idx],
                         feature_name=all_feat_cols, free_raw_data=True)
    dval   = lgb.Dataset(X_full[val_idx], y_all[val_idx],
                         reference=dtrain, free_raw_data=True)
    m = lgb.train(
        lgb_params_full, dtrain,
        num_boost_round=3000,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(150, verbose=True),
            lgb.log_evaluation(200),
        ]
    )
    oof_full[val_idx] = m.predict(X_full[val_idx],
                                   num_iteration=m.best_iteration)
    full_models.append(m)

    auc_f = roc_auc_score(y_all[val_idx], oof_full[val_idx])
    print(f"Fold {fold+1} | iter={m.best_iteration:,} | AUC={auc_f:.5f}")
    del dtrain, dval
    gc.collect()

auc_full = roc_auc_score(y_all, oof_full)
print(f"\nFull model OOF AUC: {auc_full:.5f}")

del X_full
gc.collect()


# ## 6. Combine OOF Predictions & Verify F2

# In[ ]:


small_idx_arr = np.where(small_mask)[0]
large_idx_arr = np.where(large_mask)[0]

THRESHOLD_SMALL = bt_small  # best threshold from Cell 4 Optuna-tuned model
THRESHOLD_LARGE = 0.05

# Build combined OOF probabilities
oof_combined = np.zeros(len(y_all))
oof_combined[small_idx_arr]    = oof_small
oof_combined[large_idx_arr]    = oof_full[large_idx_arr]
oof_combined[group_a_mask]     = 1.0
oof_combined[string_rule_mask] = 1.0

# Build combined hard predictions
y_pred = np.zeros(len(y_all), dtype=int)

# Small system — model threshold
y_pred[small_idx_arr] = (oof_small >= THRESHOLD_SMALL).astype(int)

# Group A — deterministic rule
y_pred[group_a_mask] = 1

# String rules — deterministic rule
y_pred[string_rule_mask] = 1

# Group 20k — full model (exclude rows already set by string rules)
mask_20k_only = group_20k_mask & ~string_rule_mask
y_pred[mask_20k_only] = (oof_full[mask_20k_only] >= THRESHOLD_LARGE).astype(int)

# Group B — full model
y_pred[group_b_mask] = (oof_full[group_b_mask] >= THRESHOLD_LARGE).astype(int)

# ── Metrics ───────────────────────────────────────────────────
tp   = ((y_pred == 1) & (y_all == 1)).sum()
fp   = ((y_pred == 1) & (y_all == 0)).sum()
fn   = ((y_pred == 0) & (y_all == 1)).sum()
prec = tp / (tp + fp)
rec  = tp / (tp + fn)
f2   = 5 * prec * rec / (4 * prec + rec)

print(f"Combined OOF results:")
print(f"  F2        : {f2:.5f}  (expected ~0.91179)")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  TP={tp:,}  FP={fp:,}  FN={fn:,}")
print(f"\n  Threshold small : {THRESHOLD_SMALL:.3f}")
print(f"  Threshold large : {THRESHOLD_LARGE:.3f}")


# ## 7. Generate Test Predictions & Save Submission

# In[ ]:


# ── Load and clean test ───────────────────────────────────────
lazy_test   = pl.scan_csv(TEST_PATH)
schema_test = lazy_test.collect_schema()
rename_test = {c: re.sub(r"[\[\]<>]", "_", c) for c in schema_test.names()}
lazy_test   = lazy_test.rename(rename_test)
test_pl     = lazy_test.collect()
print(f"Raw test shape: {test_pl.shape}")

# Drop same columns as train
renamed_null      = [rename_test.get(c, c) for c in null_cols]
renamed_string    = [rename_test.get(c, c) for c in string_cols]
renamed_dead      = [rename_test.get(c, c) for c in dead_cols]
cols_to_drop_test = [c for c in set(renamed_null + renamed_string + renamed_dead)
                     if c in test_pl.columns]
test_pl = test_pl.drop(cols_to_drop_test)
print(f"Test shape after cleaning: {test_pl.shape}")

# ── Load test string columns for rules ───────────────────────
str_test      = pl.scan_csv(TEST_PATH).select([
    "Id", "common[0].Md", "common[0].SN", "DERCapacity[0].WMax"
]).collect()

test_ids      = str_test["Id"].to_numpy()
sn_test       = str_test["common[0].SN"].to_numpy().astype(str)
md_test       = str_test["common[0].Md"].to_numpy().astype(str)
wmax_test_raw = str_test["DERCapacity[0].WMax"].fill_null(0).to_numpy()

# ── Build test group masks ────────────────────────────────────
wmax_test_num = test_pl["DERCapacity_0_.WMax"].fill_null(0).to_numpy() \
                if "DERCapacity_0_.WMax" in test_pl.columns \
                else wmax_test_raw

small_test       = wmax_test_num <= 12000
large_test       = ~small_test
group_a_test     = np.isin(wmax_test_num, list(GROUP_A_WMAX))
group_20k_test   = np.isin(wmax_test_num, list(GROUP_20K_WMAX))
rule_sn_test     = (sn_test == "1100058974.0") | (sn_test == "None")
rule_md_test     = (md_test == "DER Simulator") & (wmax_test_raw > 12000)
rule_md_null_t   = (md_test == "None") & (wmax_test_raw > 12000)
string_rule_test = rule_sn_test | rule_md_test | rule_md_null_t
group_b_test     = (large_test & ~group_a_test
                    & ~group_20k_test & ~string_rule_test)

print(f"\nTest group sizes:")
print(f"  Small (WMax ≤ 12k)    : {small_test.sum():,}")
print(f"  Group A (rule=1)      : {group_a_test.sum():,}")
print(f"  Group 20k             : {group_20k_test.sum():,}")
print(f"  String rules (rule=1) : {string_rule_test.sum():,}")
print(f"  Group B               : {group_b_test.sum():,}")
total_check = (small_test.sum() + group_a_test.sum() + group_20k_test.sum()
               + string_rule_test.sum() + group_b_test.sum())
print(f"  Total (check)         : {total_check:,}  (expected {len(test_ids):,})")

# ── Engineer features and predict ────────────────────────────
test_pd   = test_pl.to_pandas()
test_pd   = add_features(test_pd)
test_cols = [c for c in all_feat_cols if c in test_pd.columns]
X_test    = test_pd[test_cols].values.astype(np.float32)
del test_pd, test_pl, str_test
gc.collect()

print(f"\nX_test shape: {X_test.shape}")

# Small system — average of 5 small models
small_test_idx = np.where(small_test)[0]
preds_small    = np.mean(
    [m.predict(X_test[small_test], num_iteration=m.best_iteration)
     for m in small_models], axis=0
)

# Large system — average of 5 full models
large_test_idx = np.where(large_test)[0]
preds_large    = np.mean(
    [m.predict(X_test[large_test], num_iteration=m.best_iteration)
     for m in full_models], axis=0
)

del X_test
gc.collect()

# ── Assemble final predictions ────────────────────────────────
final_labels = np.zeros(len(test_ids), dtype=int)

# Small system — model threshold
final_labels[small_test_idx] = (preds_small >= THRESHOLD_SMALL).astype(int)

# Group A — deterministic rule (100% anomaly in train)
final_labels[group_a_test] = 1

# String rules — deterministic rule (100% anomaly in train)
final_labels[string_rule_test] = 1

# Group 20k and Group B — large model predictions
large_20k_in_large = group_20k_test[large_test] & ~string_rule_test[large_test]
large_b_in_large   = group_b_test[large_test]

final_labels[large_test_idx[large_20k_in_large]] = (
    preds_large[large_20k_in_large] >= THRESHOLD_LARGE
).astype(int)

final_labels[large_test_idx[large_b_in_large]] = (
    preds_large[large_b_in_large] >= THRESHOLD_LARGE
).astype(int)

# ── Save submission ───────────────────────────────────────────
submission = pd.DataFrame({"Id": test_ids, "Label": final_labels})
submission.to_csv(OUT_DIR + "submission.csv", index=False)

# ── Verify ────────────────────────────────────────────────────
sub_check = pd.read_csv(OUT_DIR + "submission.csv")
print(f"\nTest stats:")
print(f"  Total rows         : {len(final_labels):,}")
print(f"  Predicted anomalies: {final_labels.sum():,}  ({final_labels.mean():.4f})")
print(f"\nVerification:")
print(f"  Rows    : {len(sub_check):,}  (expected 1,012,785)")
print(f"  Columns : {list(sub_check.columns)}")
print(f"  Labels  : {sorted(sub_check['Label'].unique().tolist())}")
print(f"  No nulls: {sub_check['Label'].isnull().sum() == 0}")

print(f"\n{'='*60}")
print(f"  FINAL RESULTS")
print(f"{'='*60}")
print(f"  Small system : AUC={auc_small:.5f}  F2={f2_small:.5f}")
print(f"  Full model   : AUC={auc_full:.5f}")
print(f"  Combined OOF : F2={f2:.5f}")
print(f"{'='*60}")
print(f"\nSubmission saved to: {OUT_DIR}submission.csv")


# In[ ]:




