# Kept vs Removed Techniques

Reference notebook: `cyber-physical-anomaly-detection-for-der-systems.ipynb`

---

## Techniques Retained in Final

### 1. Data Quality Gate Before Modeling
- Strict schema sanitation and removal of non-informative columns.
- Numeric feature focus for model training.

Rationale: Reduces noise and leakage risk; stabilizes folds and threshold transfer.

---

### 2. Stratified CV with OOF-Based F2 Thresholding
- 5-fold StratifiedKFold for both LightGBM stages.
- `find_best_threshold()` / `f2_score()` workflow.

Rationale: Prevents threshold selection from train-only bias; makes subgroup merge logic measurable and reproducible.

---

### 3. WMax-Driven Subgroup Architecture
- `small_mask` (WMax ≤ 12,000), `large_mask`, Group A, Group 20k, Group B routed separately.

Rationale: Converts heterogeneous global classification into structured local decisions; improves calibration and rule applicability.

---

### 4. Deterministic Rules for High-Confidence Slices
- Group A hard rule (always Label=1).
- String-rule masks from `common[0].SN` / `common[0].Md`.

Rationale: Eliminates model uncertainty on near-deterministic subpopulations.

---

### 5. Physics and Compliance-Centered Feature Core
- Ratio features: `W_over_WMax`, VA/Var ratios, `W_over_VA`.
- Limit/violation flags: `W_exceeds_WMax`, `VA_exceeds_VAMax`.
- Compliance deviations: `dev_ESHz*`, `dev_ESV*`, `dev_W*`, `compliance_score`, `n_deviant`.
- Log transforms and system indicators.

Rationale: Aligns model input with DER operating constraints and anomaly mechanics.

---

### 6. LightGBM Small Branch + LightGBM Full Branch
- Small branch: Optuna-derived tuned hyperparameters.
- Full-data branch: provides scores for Group 20k and Group B.

Rationale: Balanced tradeoff between expressiveness and operational simplicity; maintains a coherent model family across branches.

---

### 7. End-to-End Monolithic Execution
- Raw CSV to `submission.csv` in a single notebook runtime.

Rationale: Eliminates fragile inter-notebook artifact coupling; simpler to reproduce and validate.

---

## Techniques Not Retained

### 1. Single-Pass Baseline Without CV
Removed from: `der-anomaly-v1-baseline.ipynb`

Reason: Lower reliability than OOF/CV thresholded pipeline.

---

### 2. Broad Exploratory Feature Families
Removed examples: `GridV_*` aggregates; PF and phase aggregate families from Stage 3.

Reason: Limited incremental signal relative to complexity and noise introduced. Final pipeline retained a tighter 28-feature physics-consistent core.

---

### 3. XGBoost Branch Ensembles
Removed from: `small-system-training.ipynb`, `large-system-training.ipynb`, `nb4-final-submission.ipynb`

Reason: Additional training and runtime complexity without selection into final architecture.

---

### 4. CatBoost and Tri-Model Blending Stack
Removed from: `final.ipynb`

Reason: Complexity and leaderboard overfit risk; final architecture selected the simpler LightGBM-only stack.

---

### 5. Isotonic Calibration Layer
Removed from: `final.ipynb`

Reason: Extra calibration stage not carried into final execution.

---

### 6. Aggressive Heuristic Overrides
Removed from: `final.ipynb`

Reason: Group B forcing is brittle under distribution shift and inconsistent with the conservative final routing logic.

---

### 7. Multi-Notebook Artifact Dependency Chain
Removed from: NB1–NB4 modular production branch.

Reason: Operationally fragile due to multiple artifact handoffs; monolithic execution is simpler and more reliable.

---

### 8. Empty Placeholder Files
Files: `03-cv-engineered-test-ipynb.xpynb`, `04-large-system.xpynb`, `der-experiments-ipynb.xpynb`, `notebook-der-final.xpynb`

Reason: No executable content.

---

## Partially Retained (Concept Kept, Implementation Replaced)

| Technique | What was retained | What was replaced |
|---|---|---|
| Optuna workflow | Small-branch tuned parameter profile | Standalone NB2 artifact chain |
| Modular branch decomposition | Subgroup-specific training and thresholding concept | Unified final notebook flow |
| Feature engineering breadth | Core high-signal engineered blocks | Long-tail exploratory features |

---

## Selection Principle

The final notebook retains methods that are structurally robust, subgroup-aware, physics/compliance-aligned, and reproducible in a single execution. Methods that increased model stack complexity, calibration burden, or dependency fragility without a clear durable performance gain were not carried forward.
