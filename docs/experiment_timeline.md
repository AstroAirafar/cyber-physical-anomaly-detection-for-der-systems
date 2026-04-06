# DER Experimentation Timeline

Reference notebook: `cyber-physical-anomaly-detection-for-der-systems.ipynb`

## Final Pipeline Snapshot

The final notebook implements a single end-to-end pipeline from raw train/test CSV to submission:

1. Raw CSV load and schema sanitization via Polars; numeric feature selection (drop null/constant/string columns).
2. Group routing by `DERCapacity[0].WMax` and string rules:
   - Small systems: WMax ≤ 12,000
   - Group A: WMax ∈ {14000, 16000, 18000} → Label=1
   - Group 20k: WMax == 20,000
   - String rules: SN/Md deterministic anomaly masks → Label=1
   - Group B: remaining large-system rows after all exclusions
3. `add_features()` with 28 engineered features — ratios, compliance deviations, log transforms, system flags.
4. Small-system 5-fold LightGBM model (Optuna-derived hyperparameters, GPU).
5. Full-data 5-fold LightGBM model for large branches (Group 20k and Group B scoring).
6. Thresholded and rule-based OOF merge, then same routing applied for test inference.
7. Submission generation (`Id`, `Label`).

---

## Chronological Evolution

### Stage 0: Initial Single-Model Baseline
Source: `der-anomaly-v1-baseline.ipynb`

Change introduced:
- Direct `train.csv`/`test.csv` LightGBM workflow.
- Single training pass with no CV or OOF framework.
- Manual threshold probing and hard-coded final threshold.

Retained in final:
- LightGBM model family.

Removed in final:
- Single-model/no-CV design and manual ad hoc thresholding.

Why it underperformed:
- No robust OOF-based threshold transfer.
- No subgroup routing by WMax or string signatures.
- No engineered compliance/ratio feature stack.

---

### Stage 1: Data Audit and Cleaning Foundation
Source: `00-eda-and-cleaning-ipynb.ipynb`

Change introduced:
- Null/constant/string audit and deterministic drop lists.
- `keep_cols.json`, `dead_cols.json`, `meta.json`, clean parquet exports.
- Class balance diagnostics and `scale_pos_weight` metadata.

Retained in final:
- Strict column sanitation logic and cleaned numeric feature set (conceptually).

Removed in final:
- Intermediate parquet artifact dependency — the final notebook is self-contained from raw CSV.

Why it succeeded:
- Stabilized input schema and removed noise and leak-prone columns.
- Enabled reproducible downstream training across notebooks during development.

---

### Stage 2: CV Baseline and OOF Thresholding
Source: `01-baseline-cv-ipynb.ipynb`

Change introduced:
- Stratified 5-fold LightGBM CV.
- OOF predictions and F2 threshold search.
- Baseline leaderboard-calibrated submission workflow.

Retained in final:
- Stratified CV, OOF threshold optimization, LightGBM core parameter family.

Removed in final:
- Single-branch global model assumption.

Why it succeeded:
- Reduced threshold overfitting and improved transferability to test scoring.
- Established OOF as the model-selection signal.

---

### Stage 3: Broad Feature Expansion
Source: `02-features-ipynb.ipynb`

Change introduced:
- Large engineered feature set: power ratios, phase imbalance, PF diagnostics, grid/irradiance placeholders.
- Exported engineered train/test artifacts.

Retained in final:
- Core electrical ratio family: `W_over_WMax`, VA/Var ratios, over-limit flags.

Removed in final:
- Many broad/low-yield families: `GridV_*` aggregates, several PF/phase composite blocks.

Outcome:
- Produced key high-value primitives alongside a large body of low-signal features.
- Feature breadth outpaced signal quality; many additions did not carry through to the final design.

---

### Stage 4: Structural Split Discovery — Small vs Large
Source: `03-cv-engineered-ipynb.ipynb`

Change introduced:
- Explicit WMax split: `small_mask` vs `large_mask`.
- Small-system-focused CV training path.
- Compliance deviation features and compact engineered subset.

Retained in final:
- WMax split and the compliance/rule-aware feature direction — both retained and expanded.

Removed in final:
- Minimal partial feature set from this stage replaced by the full 28-feature `add_features()` function.

Why it succeeded:
- Converted the problem from one heterogeneous global model into subgroup-specialized inference.
- This is the central architectural pivot of the final pipeline.

---

### Stage 5: Small-System Optuna and Rule-Assisted Merge
Source: `05-optuna-small-system-ipynb.ipynb`

Change introduced:
- Optuna hyperparameter tuning for the small branch.
- Group A rule integration in the merge path.
- Combined predictions using masks from the prior stage.

Retained in final:
- Small-system Optuna-tuned parameter profile and Group A deterministic routing.

Expanded in final:
- String rules and explicit Group 20k handling added inside unified routing.

Why it succeeded:
- Improved small-branch robustness through tuned complexity and regularization.
- Enabled reliable thresholding of the most separable subgroup.

---

### Stage 6: Near-Final Monolithic Pipeline
Source: `cyber-physical-anomaly-detection-final-ipynb.ipynb` (versions 1 and 2)

Change introduced:
- End-to-end raw-to-submission notebook.
- Full routing masks: small, Group A, Group 20k, string rules, Group B.
- 28-feature `add_features()` implementation.
- Dual LightGBM setup: small tuned model + full model for large branches.

Retained in final:
- Kept almost verbatim. This stage is the direct precursor to the ground-truth final.

Why it succeeded:
- Consolidated all retained ideas into a coherent inference graph.
- Eliminated inter-notebook dependency fragility.

---

### Stage 7: Modular Production Branch (NB1 → NB4)
Sources: `nb1-der-setup.ipynb`, `nb2-small-optuna.ipynb`, `nb2-large-optuna.ipynb`, `small-system-training.ipynb`, `large-system-training.ipynb`, `nb4-final-submission.ipynb`

Change introduced:
- Setup, tuning, branch training, and assembly separated into multiple notebooks.
- LGB + XGB branch ensembles with blend-alpha search and subgroup-specific thresholds (`bt_20k`, `bt_b`).

Retained in final:
- Subgroup decomposition logic and many engineered primitives.

Removed in final:
- XGBoost branch ensembles and file-heavy staged assembly.

Outcome:
- Strong experimentation harness for branch-specific testing.
- Extra model families and staged file dependencies were not carried into the final architecture.

---

### Stage 8: Multi-Model Booster Branch
Source: `final.ipynb`

Change introduced:
- Multi-model blend: LightGBM + XGBClassifier + CatBoostClassifier with Isotonic calibration.
- Rule priorities with probability overrides and forced Group B anomaly bias.

Retained in final:
- None of the advanced booster stack. Rule-routing concepts were already present from prior stages.

Why it was discarded:
- High complexity and elevated risk of leaderboard overfit.
- Aggressive heuristics (notably Group B forcing) were inconsistent with the conservative final routing logic.

---

### Stage 9: Final Ground Truth
Source: `cyber-physical-anomaly-detection-for-der-systems.ipynb`

Converged design:
- LightGBM-only modeling stack: small tuned model + full model, with deterministic rules.
- 28-feature engineered layer aligned to DER physics and compliance behavior.
- Explicit subgroup routing and reproducible thresholded merge.

---

## Notebook-by-Notebook Delta vs Final

### `der-anomaly-v1-baseline.ipynb`
- Added: fast end-to-end baseline.
- Removed in final: non-CV, manually tuned single-threshold design.
- Retained in final: LightGBM model family.

### `00-eda-and-cleaning-ipynb.ipynb`
- Added: standalone cleaning artifact pipeline.
- Removed in final: dependency on precomputed parquet/json artifacts.
- Retained in final: cleaning principles and usable-column logic.

### `01-baseline-cv-ipynb.ipynb`
- Added: 5-fold CV + OOF threshold sweep.
- Removed in final: global single-branch architecture.
- Retained in final: CV + F2 threshold optimization pattern.

### `02-features-ipynb.ipynb`
- Added: broad engineered feature library.
- Removed in final: multiple low-yield feature families (GridV/PF/phase aggregate variants).
- Retained in final: core ratio/limit and deviation-derived feature direction.

### `03-cv-engineered-ipynb.ipynb`
- Added: WMax split and small-model isolation.
- Removed in final: partial feature set from this stage replaced by full 28-feature function.
- Retained in final: split architecture (expanded).

### `05-optuna-small-system-ipynb.ipynb`
- Added: Optuna search for small branch and rule-aware merge.
- Removed in final: reliance on upstream notebook artifacts for assembly.
- Retained in final: tuned small-model hyperparameter profile and routing logic.

### `cyber-physical-anomaly-detection-final-ipynb.ipynb`
- Added: near-complete monolithic final architecture.
- Removed in final: minor implementation differences only.
- Retained in final: effectively the full architecture.

### `nb1-der-setup.ipynb`
- Added: modular masks, feature matrix exports, split metadata.
- Removed in final: file-fragmented inter-notebook execution dependency.
- Retained in final: subgroup decomposition concepts.

### `nb2-small-optuna.ipynb` and `nb2-large-optuna.ipynb`
- Added: dedicated Optuna studies for small and large branches.
- Removed in final: external Optuna artifact dependency.
- Retained in final: tuned small-branch parameter profile; large-branch tuning lessons reflected in full-model settings.

### `small-system-training.ipynb` and `large-system-training.ipynb`
- Added: LGB + XGB dual-branch training and blend weights.
- Removed in final: XGBoost training path and alpha blending.
- Retained in final: branch-level thresholding concept.

### `nb4-final-submission.ipynb`
- Added: modular final assembler with subgroup thresholds and assertions.
- Removed in final: staged file dependency chain.
- Retained in final: route-then-assemble inference pattern.

### `final.ipynb`
- Added: CatBoost/XGB/LGB blend, Isotonic calibration, aggressive probability overrides.
- Removed in final: all non-LightGBM families, calibration, and forced Group B anomaly bias.
- Retained in final: none of the advanced booster stack.
