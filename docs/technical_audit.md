# Technical Audit

Reference notebook: `cyber-physical-anomaly-detection-for-der-systems.ipynb`

---

## 1. Why the Final Approach Works

### A. WMax-Based Segmentation

WMax partitions DER operating regimes with structurally different label behavior and decision boundaries. Using a single global model forces one boundary to absorb heterogeneous asset scales, causing unstable precision-recall tradeoffs. The final routing resolves this by:

- Assigning a dedicated model to small systems.
- Applying deterministic rules to Group A and string-rule slices.
- Scoring remaining large slices through a separate full-model pathway.

This reduces class-conditional overlap, converts one high-variance boundary into several lower-variance ones, and preserves high-confidence slices from being diluted by probabilistic model noise. The WMax split was introduced in Stage 4 of the experiment timeline and is the central architectural decision of the final pipeline.

---

### B. High-Signal Engineered Features

The final 28-feature set is ratio and deviation-based rather than raw-value-heavy. Features encode normalized stress against declared capacity and policy configuration:

- Ratios (`W_over_WMax`, `VA_over_VAMax`, Var ratios) remove scale confounding across DER sizes.
- Violation flags (`W_exceeds_WMax`, `VA_exceeds_VAMax`) map directly to physically implausible states.
- Compliance residuals (`dev_ESHz*`, `dev_ESV*`, `dev_W*`) capture latent misconfiguration that raw telemetry alone does not expose.
- `n_deviant` and `compliance_score` aggregate policy drift into dense scalar representations.

These features were introduced across Stages 3–5 and retained through the final design. The broad feature expansion from Stage 3 produced this core alongside a large volume of low-signal additions; only the core carried through.

---

### C. LightGBM Model Family

LightGBM is well-suited to this problem because:

- It handles nonlinear feature interactions in mixed-scale engineered tabular data efficiently.
- It is robust with medium-dimensional feature vectors and large row counts.
- It handles sparse indicator and clipped ratio features without heavy preprocessing.

XGBoost and CatBoost were tested (Stages 7–8) and are plausible candidates for this data type. They were not retained due to the complexity/gain tradeoff relative to the simpler LightGBM-only stack, not because they are categorically unsuitable.

---

### D. OOF-Based F2 Threshold Optimization

The competition metric is F2 (beta=2), which weights recall twice as heavily as precision. AUC alone is insufficient — the decision threshold controls the operating point. Key points:

- Without threshold tuning, the same model can underperform substantially on F2 despite strong AUC.
- Routing-specific thresholding is necessary because subgroup score distributions differ.
- OOF-based selection reduces in-fold optimism and makes the threshold policy transferable to the test set.

This pattern was introduced in Stage 2 and retained unchanged through the final pipeline.

---

## 2. Failure Analysis

### Failure 1: Single Global LightGBM Baseline

What was attempted: One global model without subgroup decomposition.

Why it failed: A single decision boundary absorbed heterogeneous DER regimes, producing an unstable precision-recall tradeoff and weaker threshold transfer to the test set.

Failure classification: Incorrect structural assumption (homogeneity); weak validation design in early form.

Source: Stage 0 (`der-anomaly-v1-baseline.ipynb`).

---

### Failure 2: Broad Feature Expansion

What was attempted: Large expansion of engineered features beyond the core ratio/compliance set — `GridV_*` aggregates, PF and phase composites.

Why it failed: Added many weak or redundant predictors, increasing model search space and noise. Only a subset of the expanded set had durable signal.

Failure classification: Feature quantity prioritized over feature specificity.

Source: Stage 3 (`02-features-ipynb.ipynb`).

---

### Failure 3: XGBoost Branch Ensembles

What was attempted: LGB + XGB parallel branch training with alpha blending and subgroup thresholds.

Why it failed: Additional model family complexity did not produce sufficient durable gain relative to the simpler LGB-only routed stack. Operational and tuning burden increased without commensurate performance improvement.

Failure classification: Complexity/gain tradeoff.

Source: Stage 7 (`small-system-training.ipynb`, `large-system-training.ipynb`).

---

### Failure 4: CatBoost/XGB/LGB Tri-Model Blend with Isotonic Calibration

What was attempted: Tri-model blend with Isotonic calibration in `final.ipynb`.

Why it failed: Adding a calibration and blend hyper-surface on top of an already segmented system introduced instability. The final selected pipeline rejected this as high complexity relative to the retained architecture.

Failure classification: Overfitting risk; complexity without stable gain.

Source: Stage 8 (`final.ipynb`).

---

### Failure 5: Aggressive Group B Probability Forcing

What was attempted: Heuristic probability/label forcing for Group B in `final.ipynb`.

Why it failed: Hard overrides are brittle under distribution differences and inflate false positives when subgroup composition shifts. The approach was inconsistent with the conservative routing logic of the final pipeline.

Failure classification: Incorrect assumption; insufficient stress-testing for distribution shift.

Source: Stage 8 (`final.ipynb`).

---

## 3. Validation and Leakage Audit

### A. Validation Strategy

Correct aspects:
- Stratified 5-fold CV with OOF threshold tuning is sound for binary F2 optimization at this scale.
- Segment-aware thresholding after routing is methodologically consistent with the final decision logic.

Incomplete aspects:
- No explicit group-aware split by entity-like identifiers (SN/Md-derived surrogate keys).
- If repeated asset signatures exist across folds, fold independence may be weaker than assumed.

Assessment: Sound baseline CV design; not maximal leakage-robustness for a rule-heavy routing pipeline.

---

### B. Leakage Risk — Feature Engineering

Low risk:
- `add_features()` is row-local and target-free (ratios, deviations, logs, flags).
- No target encoding or any transformation derived from the label is used.

Residual consideration:
- Feature nominal values (e.g., 65.0 Hz, 112.0 V) are fixed constants derived from domain knowledge, not from observed label distributions. This is not leakage.

Assessment: No direct feature leakage identified.

---

### C. Leakage Risk — Rule-Based Grouping

Risk surface:
- Rules are defined based on observed label behavior of specific WMax/SN/Md slices in the full training set.
- Rule definitions are not re-learned per fold during OOF evaluation.

Implication:
- Rule-covered OOF performance may be mildly optimistic relative to a fully nested rule-discovery protocol.

Assessment: No hard label leakage from the test set. Mild model-selection leakage risk in the rule discovery protocol.

---

### D. OOF vs Leaderboard Consistency

Observation: Small OOF-to-public-LB gaps were consistent across the retained experiment trajectory.

Assessment: Historical consistency supports the validity of the current validation design for this competition distribution. Remaining mismatch risk is concentrated in the deterministic rule slices and the fixed `THRESHOLD_LARGE = 0.05` under private-set distribution shift.

---

## 4. Known Weaknesses of the Final Pipeline

**Rule fragility under distribution shift**
Deterministic SN/Md and Group A assignments assume stationarity of those signatures. If test or private data semantics differ, hard rules can dominate prediction error.

**Fixed `THRESHOLD_LARGE = 0.05`**
One threshold is applied to both Group 20k and Group B, which are behaviorally different subpopulations and likely have different optimal operating points.

**Undifferentiated large-regime treatment**
Group 20k receives routing distinction but not a dedicated model. This may underfit subgroup-specific structure.

**Non-entity-aware validation split**
StratifiedKFold balances labels but does not prevent near-duplicate asset signatures from appearing across folds. This can overestimate generalization in a pipeline where rules and identifiers are influential.

**Hard-coded regime boundaries**
The WMax cutoff at 12,000 and `is_large_system` threshold at 55,000 are static. These boundaries may not be optimal under a shifted deployment or data distribution.

**No confidence-aware fallback**
All routing and threshold decisions are hard binary. Rows near threshold boundaries have no uncertainty signal or abstention path.

---

## 5. Audit Summary

The final pipeline is technically coherent and well-optimized for this competition setting through the combination of subgroup decomposition, physics/compliance-aligned features, LightGBM CV with F2 threshold optimization, and deterministic high-confidence routing.

The primary risks are in rule stationarity, the fixed large-threshold policy, and the absence of entity-aware validation in a rule-heavy decision graph — not in the base modeling approach.
