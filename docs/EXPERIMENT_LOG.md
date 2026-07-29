# Experiment log

One row per version. Every number is out-of-fold log loss measured on competition data only, or a public leaderboard score where stated. Public covers roughly 20 percent of the test file, about 2000 rows, so differences of a few thousandths there are inside its standard error.

## 1. Chronological log

| Version | Hypothesis under test | Change | OOF | Public | Verdict |
| --- | --- | --- | --- | --- | --- |
| V1 | a linear model with clinical features beats the class prior | Logistic Regression, 38 features | 0.4460 | not submitted | keep as reference |
| V2 | diverse learners make decorrelated errors, so stacking helps | softmax stack over 7 learners | 0.3987 | 0.40898 | submitted, rank 18; the wrong candidate was sent |
| V3 | select by cross validation, not by leaderboard | Optuna, convex blend, temperature scaling | 0.37700 | 0.38483 | rank 9, large improvement |
| V4 | variance reduction improves the private estimate | seed averaging, repeated stratified folds, wider search | 0.37758 | 0.38792 | no real regression, difference inside noise |
| V5 | confirm generalisation, stabilise the blend | adversarial check, rare level merge, blend shrinkage 0.3 | 0.37588 | 0.38801 | best CV so far, public flat |
| V6 | test external PBC augmentation | augmentation cell never executed, `pbc.csv` absent | not comparable | not submitted | void run, plus an in sample calibration bug |
| V7 | external data admitted only behind a CV gate | PBC into training folds, held out calibrator choice | 0.37092 | 0.38324 | gate accepted, rank 11 at the time |
| V8 | a wider combiner extracts more | more seeds, wider combiner, median imputation retained | 0.37112 | 0.38401 | rejected, diagnosis in section 3 |
| **V9** | boosters must see native NaN | native NaN for boosters, then PBC augmentation, temperature scaling | **0.36991** | **0.38195** | final entry, rank 10 |

## 2. Version 9 internal comparisons

### 2.1 Imputation policy, everything else held fixed

| Model | median imputed | native NaN | delta |
| --- | --- | --- | --- |
| XGBoost | 0.3747 | 0.3736 | 0.0011 |
| LightGBM | 0.3759 | 0.3752 | 0.0007 |
| HistGradientBoosting | 0.3798 | 0.3787 | 0.0011 |

Three frameworks moved the same direction. Each gain is small and no confidence interval was computed, so the claim stays directional.

### 2.2 PBC augmentation, training folds only

| Model | competition only | plus PBC | delta |
| --- | --- | --- | --- |
| XGBoost | 0.3736 | 0.3700 | 0.0036 |
| LightGBM | 0.3752 | 0.3714 | 0.0038 |
| HistGradientBoosting | 0.3787 | 0.3744 | 0.0043 |
| CatBoost native | 0.3815 | 0.3793 | 0.0022 |

### 2.3 Combiners and calibration

| Configuration | OOF |
| --- | --- |
| no-PBC blend, protected floor | 0.37370 |
| PBC augmented blend | 0.37018 |
| no-PBC plus PBC probability mix, optimal weight on PBC 1.00 | 0.37018 |
| raw blend, held out | 0.37383 |
| temperature scaling, held out | 0.37377 |
| per-class isotonic, held out | 0.38243 |

### 2.4 Final candidate set and the gate

| Candidate | Calibrated OOF | Public |
| --- | --- | --- |
| `v9_lean_blend` | 0.36988 | 0.38228 |
| `v9_aug_single_xgb` | 0.36991 | 0.38195 |
| `v9_pbc_aug_blend` | 0.37018 | 0.38254 |
| `v9_combo` | 0.37018 | not submitted |
| `v9_no_pbc` | 0.37370 | not submitted |

Anchors: bar to beat 0.37370, version 7 anchor 0.37092, margin 1e-3. Best challenger 0.36988, clearing the version 7 anchor by 0.00104 as printed by the gate cell.

## 3. Why version 8 failed

Version 8 stacked three changes at once: broader augmentation, a wider combiner, and more seeds. Public worsened from 0.38324 to 0.38401 while out-of-fold barely moved, 0.37092 to 0.37112. Inspection of the pipeline showed median imputation still running ahead of the boosters, so the NaN structure that augmentation was supposed to exploit had already been erased. Releasing that single constraint produced the entire version 9 improvement. The methodological lesson is blunt: change one variable per experiment, otherwise the result is unreadable.

## 4. Generalization gap over time

| Version | Public minus OOF |
| --- | --- |
| V3 | 0.0078 |
| V4 | 0.0103 |
| V5 | 0.0121 |
| V7 no PBC | 0.0106 |
| V7 plus PBC | 0.0123 |
| V9 primary | 0.0120 |

The gap stays in a narrow band while the absolute score improves. Fold memorisation would show up as out-of-fold scores continuing to fall while public stalls or worsens, that is, as a widening gap. Nothing of that shape appears, although V4 and V5 did improve out of fold while public drifted the other way, which is exactly why the anchor rule was introduced.

## 5. Ideas tested and rejected

| Idea | Reason for rejection |
| --- | --- |
| class weighting for the rare `CL` class | distorts the predicted prior, which a proper scoring rule punishes |
| per-class isotonic calibration | 0.38243 against 0.37377 on held out data; overfits 317 rows |
| unconstrained softmax stacking as the final combiner | 0.3943 to 0.3970 across runs, consistently behind the convex blend |
| density ratio importance weighting after the adversarial finding | with AUC near one the weights degenerate onto a few tail rows, giving a high variance estimate of 0.4237 against 0.3940 unweighted |
| dropping `Prothrombin_Time` to remove the adversarial signal | costs 0.0138 of adversarial AUC while removing the strongest predictor; the shift is distributed, so surgery does not work |
| PCA on low importance columns, full Mayo risk score, diagnosis date feature | interpretability loss, coefficient and unit risk, outcome adjacency |
| resampling the rare class | breaks calibration, which is the metric |
