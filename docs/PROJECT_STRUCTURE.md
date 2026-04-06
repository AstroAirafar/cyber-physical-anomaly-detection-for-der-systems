# Project Structure

```
cyber-physical-anomaly-detection-for-der-systems/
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

## File Descriptions

### Root
- `README.md` — Project overview: problem, approach, results, pipeline diagram, and reproducibility instructions.
- `cyber-physical-anomaly-detection-for-der-systems.ipynb` — Final end-to-end notebook: raw CSV ingestion to `submission.csv`.
- `RESULTS.md` — Score progression, experiment summary, and final architecture summary.
- `RUN_INSTRUCTIONS.md` — Environment setup, data paths, execution steps, and submission validation.
- `experiments_table.csv` — Tabular record of all 24 experiments with change description, retention decision, result, and observation.

### docs/
- `PROJECT_STRUCTURE.md` — This file.
- `experiment_timeline.md` — Chronological reconstruction of the full development history across 9 stages, with per-notebook delta against the final ground truth.
- `final_pipeline_breakdown.md` — Exact technical specification of the final pipeline: all 28 features, model hyperparameters, routing masks, validation strategy, and excluded approaches.
- `kept_vs_removed.md` — Structured classification of every technique attempted, with retention decision and rationale for each.
- `technical_audit.md` — Technical analysis of why the final approach works, failure analysis of the top 5 discarded approaches, validation and leakage audit, and documented weaknesses of the final pipeline.
