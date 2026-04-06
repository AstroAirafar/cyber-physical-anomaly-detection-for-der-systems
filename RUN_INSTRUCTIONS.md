# Run Instructions

## 1. Environment Setup

```bash
pip install -U pip
pip install polars pandas numpy scikit-learn lightgbm optuna pyarrow jupyter
```

`polars` is required for CSV ingestion and schema sanitization. The notebook will fail at Cell 2 without it.

## 2. Data Setup

Competition data files required:
- `train.csv`
- `test.csv`

The notebook expects Kaggle input paths. Attach the competition dataset before running:

```
/kaggle/input/competitions/cyber-physical-anomaly-detection-for-der-systems/train.csv
/kaggle/input/competitions/cyber-physical-anomaly-detection-for-der-systems/test.csv
```

To run locally, update `TRAIN_PATH` and `TEST_PATH` in Cell 1 to point to local file paths.

## 3. Execution

**Final notebook:** `cyber-physical-anomaly-detection-for-der-systems.ipynb`

1. Open the notebook.
2. Run all cells from top to bottom.
3. Confirm the final cell writes `submission.csv` and prints the verification block — row count, columns, label values, and null check.

## 4. Submission

Output file: `/kaggle/working/submission.csv`

Expected format:
- Columns: `Id`, `Label`
- Label values: `0` or `1` only
- Row count: 1,012,785
- No null values

## 5. Non-Interactive Execution (Optional)

```bash
jupyter nbconvert --to notebook --execute "cyber-physical-anomaly-detection-for-der-systems.ipynb" --output executed_final.ipynb
```

**GPU note:** Cell 4 uses `"device": "gpu"` for the small-system model. On a CPU-only machine, change this to `"device": "cpu"` in `lgb_params_small`. Results are identical; training time will be longer.
