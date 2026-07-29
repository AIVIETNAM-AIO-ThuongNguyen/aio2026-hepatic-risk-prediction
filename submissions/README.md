# Submissions

This folder is intentionally empty of CSV files in the initial commit. Prediction files are produced by the notebook and land in the `outputs/` folder of your run directory. Copy the ones you actually submitted into this folder yourself, so that provenance is beyond doubt.

## Candidate files written by the notebook

| File | Description | OOF | Public |
| --- | --- | --- | --- |
| `submission_v9_xgb_single.csv` | single XGBoost, PBC augmented folds, temperature scaled. **Primary entry.** | 0.36991 | 0.38195 |
| `submission_v9_lean_blend.csv` | shrunk convex blend, best out-of-fold candidate | 0.36988 | 0.38228 |
| `submission_v9_pbc_aug_blend.csv` | augmented four booster blend | 0.37018 | 0.38254 |
| `submission_v9_combo.csv` | probability mix of the no-PBC and augmented blends, fitted weight 1.00 on the augmented side, so numerically identical to the blend | 0.37018 | not submitted |
| `submission_v9_no_pbc.csv` | competition data only. Protected floor, kept so that the augmentation decision stays reversible. | 0.37370 | not submitted |

The primary entry is the single model rather than the marginally better blend. The two differ by 0.00003 out of fold, which is inside seed noise, and the simpler artifact is easier to defend and to reproduce.

## Format contract

Columns in this exact order: `id`, `Status_C`, `Status_CL`, `Status_D`. Row order matches `aio26_sample-submission.csv`. Every row sums to 1.0 within floating point tolerance, which the notebook asserts before writing. 10000 prediction rows plus a header.

## Why the files are not committed for you

A committed CSV that cannot be traced to a specific run is worse than no CSV at all. Only files copied directly from the run that produced your leaderboard score belong here.
