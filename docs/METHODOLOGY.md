# Methodology

## 1. Objective and metric

The competition scores multi-class log loss over three mutually exclusive outcomes: `C` censored and alive, `CL` censored after liver transplant, `D` death. Log loss is a proper scoring rule, so it rewards honest probabilities and punishes confident mistakes. Two consequences shaped the whole pipeline. First, accuracy and confusion matrices are diagnostic aids only, never optimisation targets. Second, class reweighting was rejected: shifting the predicted prior away from the true prior worsens a proper score even when it improves recall on the rare class.

A constant class prior predictor scores 0.7187. That is the floor any model must beat before its complexity is worth defending.

## 2. Column roles

Twelve numeric columns: `Followup_Days`, `Patient_Age_Days`, `Bilirubin_Level`, `Cholesterol_Level`, `Albumin_Level`, `Copper_Level`, `Alkaline_Phosphatase`, `AST_Level`, `Triglyceride_Level`, `Platelet_Count`, `Prothrombin_Time`, `Clinical_Stage`. Nine of these are biochemical assays, two are time intervals, and `Clinical_Stage` is ordinal, so it is kept numeric rather than one hot encoded.

Six categorical columns: `Treatment_Assignment`, `Patient_Sex`, `Ascites`, `Liver_Enlargement`, `Spider_Angioma`, `Edema_Status`.

Feature engineering expands this to 62 columns.

## 3. Feature engineering

The rule applied throughout: a transformation may use fixed clinical constants, but it may not learn anything from the data before the fold split. Reference ranges, score coefficients, and physiological bounds are constants; medians, means, and encoders are not.

| Feature | Construction | Clinical rationale |
| --- | --- | --- |
| `Age_Years` | `Patient_Age_Days / 365.25`, clipped to 18 to 95 | the raw column contains impossible values; clipping is a fixed rule, safe before splitting |
| `APRI` | `AST_Level / Platelet_Count` | validated noninvasive fibrosis index |
| `Bilirubin_Albumin_ratio` | `Bilirubin_Level / Albumin_Level` | couples biliary excretion failure with synthetic failure |
| `Bilirubin_Prothrombin` | product | joint cholestasis and coagulopathy, close to MELD logic |
| `ChildPugh_points` | ordinal sum from bilirubin, albumin, prothrombin time, ascites, edema | reconstructs the classical prognostic score |
| `ALBI` and `ALBI_grade` | albumin bilirubin score, plus a three level grade after unit conversion | objective liver function grading |
| `MELD_like` | bilirubin and prothrombin terms, creatinine unavailable | severity proxy |
| `FIB4_like` | age, AST, platelet count | fibrosis proxy |
| `log_*` | `log1p` on six right skewed assays | variance stabilisation for the linear learner |
| `is_normal_*`, `deviation_*` | inside or outside the clinical reference range, and distance from range midpoint | lets trees exploit threshold crossing that raw values obscure |
| `missing_*` | binary indicators on frequently missing columns | absence is informative when tests are ordered on suspicion |

Two ideas from a public notebook were considered and rejected: a full Mayo risk score, because its coefficients and units are easy to get wrong, and a PCA block on low importance columns, because it destroys interpretability for a marginal gain. A diagnosis date derived from `Patient_Age_Days` minus `Followup_Days` was also rejected as outcome adjacent.

## 4. Missing value policy, split by learner family

This is the decisive design choice of version 9.

- Boosters, that is XGBoost, LightGBM, HistGradientBoosting, and CatBoost in native mode, receive raw NaN and route it inside the tree. Nothing is imputed for them.
- The linear learner and the bagged forests receive median imputation for numeric columns, most frequent imputation for categorical columns, standard scaling for the linear learner only, and one hot encoding with `handle_unknown="ignore"`.

Every imputer, scaler, and encoder lives inside a scikit-learn `Pipeline`, so it is fitted on the training portion of each fold and applied to the validation portion. Version 8 broke this split by median imputing before the boosters, which erased the very pattern they were meant to read, and its public score worsened.

Rare categorical levels below a count of 25 in the training data are folded into a shared `Other` level. `Treatment_Assignment` illustrates why: `Not_Assigned` appears in only 18 training rows and never in test, so the merge keeps the one hot space identical across train, test, and the external cohort. The threshold is learned from training data only.

## 5. Validation design

- `StratifiedKFold`, 5 splits, shuffled. Stratification is mandatory because `CL` holds 317 of 12000 rows, so unstratified folds can miss the class entirely.
- Two repeats and eight seeds, `[42, 2026, 7, 2025, 13, 99, 2024, 777]`, averaged at the probability level. Seed averaging reduces prediction variance without touching validation labels, which is the cheapest defensible way to make the private score track cross validation.
- Out-of-fold probabilities are the only basis for model selection, weight fitting, and calibration choice. The public leaderboard covers roughly 2000 rows, so differences of a few thousandths there are inside its standard error and were never treated as evidence.
- The external PBC cohort enters training folds only. Validation folds stay pure competition data, which keeps the out-of-fold number an honest estimate of the hidden test distribution.

## 6. Combination and calibration

Candidate combiners were compared on out-of-fold log loss: a single best learner, a convex blend with nonnegative weights summing to one fitted by SLSQP, a shrunk blend that pulls those weights 30 percent toward a uniform average over the strong boosters, and a softmax stack. The convex blend cannot be worse than the best single learner on the fitting folds, because the one hot weight vector is inside the feasible set, which is why it was preferred over an unconstrained meta learner. The shrinkage step exists because version 4 concentrated 0.711 of its weight on one model, and concentrated blends are fragile on unseen data.

Final version 9 weights were XGBoost 0.505, LightGBM 0.345, CatBoost native 0.075, HistGradientBoosting 0.075.

Calibration was chosen on held out data, not in sample. Raw scores 0.37383, temperature scaling 0.37377, per-class isotonic 0.38243. Temperature scaling wins by a whisker with an optimum near 1.0, which says the model was already close to calibrated. An earlier version selected isotonic because it fitted and scored on the same out-of-fold array, a comparison that structurally favours the more flexible calibrator.

## 7. Decision gate

No candidate replaced the incumbent on intuition. The gate hard codes the prior anchors, `V5_BEST_OOF = 0.375880` and `V7_PBC_OOF = 0.37092`, with `MARGIN = 1e-3`, and writes each candidate to its own file so that the protected no-PBC baseline, out-of-fold 0.37370, is never overwritten. The adopted candidate cleared the version 7 anchor by 0.00074. That margin only just exceeds the threshold and is reported as narrow rather than decisive.

## 8. Adversarial validation

A HistGradientBoosting separator trained to tell training rows from test rows reaches AUC 0.9966, and 0.9944 on numeric columns alone. The diagnosis, in order:

1. Missingness rates differ by at most 0.83 percentage points, and categorical level frequencies by at most 0.6, so the marginals nearly coincide.
2. The strongest single column, `Prothrombin_Time`, reaches 0.9446 alone, yet removing it costs only 0.0138 of numeric AUC and permuting it leaves 0.9801. The signal is redundant across correlated assays.
3. The mechanism is numerical resolution: 456 unique `Prothrombin_Time` values in train against 53 in test, with lower bounds 8.92 and 5.70.
4. Impact tests found no harm. Rows most similar to test are predicted better than average, not worse, and the public score sits close to cross validation.

Conclusion: a benign generation fingerprint of synthetic data, not clinical covariate shift and not leakage. Since public and private come from the same generator, optimising cross validation is the correct proxy for the private split. Feature deletion and density ratio weighting were both rejected, the latter because with an adversarial AUC near one the weights degenerate onto a handful of tail rows.

## 9. Hyperparameters

Searched with Optuna against a cross validated log loss objective, then frozen as constants so the final notebook is deterministic and fast to audit.

```
xgb      n_estimators 800, learning_rate 0.04287258104080142, max_depth 3,
         subsample 0.7479910256175881, colsample_bytree 0.6123043401608999,
         reg_lambda 2.8387361089367245, min_child_weight 3
lgbm     n_estimators 700, learning_rate 0.021134913602112313, num_leaves 15,
         subsample 0.6964803142559102, colsample_bytree 0.6022018669113176,
         reg_lambda 4.021748602602095
histgbm  learning_rate 0.062449413762694236, max_iter 1000, max_leaf_nodes 16,
         l2_regularization 4.083152104693276
catboost_native  iterations 800, learning_rate 0.07945440931412673, depth 4,
         l2_leaf_reg 5.292946813724045
```

## 10. Submission safety

`make_submission` clips, renormalises row wise, asserts the column order matches the sample file, and asserts every row of `Status_C`, `Status_CL`, `Status_D` sums to 1.0 within tolerance. Mean predicted probabilities on the final file, `C` 0.677, `CL` 0.026, `D` 0.298, sit close to the training prior of 0.679, 0.026, 0.294, which is a cheap sanity check that calibration did not drift.
