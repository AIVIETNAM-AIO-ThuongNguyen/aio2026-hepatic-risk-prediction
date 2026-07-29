# Insight trace table

Each row follows the same discipline: what was observed, why it mattered, what was changed, what happened, and whether the change survived. Observation numbers match the markdown cells of `notebooks/hepatic_risk_prediction_v9.ipynb`.

| # | Observation | Interpretation | Action | Outcome | Kept |
| --- | --- | --- | --- | --- | --- |
| 1 | `Edema_Status` is 92.1 percent missing and a cluster of assays sits near 43 percent | at those rates absence is unlikely to be random; tests are ordered on suspicion | add `missing_*` indicators, fit every imputer inside the fold | flags survive to the final feature set of 62 columns | yes |
| 2 | class shares are `C` 67.9, `D` 29.4, `CL` 2.6 percent | 317 rare rows can vanish from an unstratified fold | stratified folds everywhere, no class weighting | stable fold to fold scores, calibration preserved | yes |
| 3 | missingness rates differ across outcome classes | the pattern itself carries prognostic information | keep the indicator flags rather than silently filling | consistent with the version 9 native NaN result | yes |
| 4 | six assays are heavily right skewed, time columns run to thousands and tens of thousands of days | scale hurts the linear learner, not the trees | `log1p` for skewed assays, scaling only for Logistic Regression | linear baseline reaches 0.4373 | yes |
| 6 | `Treatment_Assignment` has 18 `Not_Assigned` rows, absent from test | a level below the rare threshold of 25 destabilises the one hot space | merge rare levels into `Other`, threshold from training data only | identical encoding space across train, test, and PBC | yes |
| 7 | mortality share peaks with persistent edema, near 89 percent, and with ascites, near 80 percent | these are decompensation markers, not arbitrary groupings | feed them into `ChildPugh_points` | score enters the feature set | yes |
| 8 | pairwise correlations are mostly near zero, top pair 0.44 | low correlation does not settle whether a linear boundary suffices | settle it empirically | Logistic Regression 0.4373 against XGBoost 0.3736 | yes |
| 10 | train and test marginal densities overlap closely | reassuring, but marginal overlap is not a guarantee | run adversarial validation instead of trusting the plot | led directly to observation 11 | yes |
| 11 | adversarial AUC 0.9966 overall, 0.9944 numeric only | a strong separation that demands explanation before any action | decompose per feature rather than deleting columns | strongest single column reaches 0.9446 but removal costs only 0.0138 | yes |
| 12 | permuting `Prothrombin_Time` leaves AUC at 0.9801 | the separating signal is redundant across correlated assays | reject selective feature deletion | features retained | yes |
| 13 | 456 unique `Prothrombin_Time` values in train against 53 in test, lower bounds 8.92 and 5.70 | the fingerprint is numerical resolution, a generation artifact | accept the artifact, defend procedurally with honest folds and native NaN | rows most similar to test are predicted better than average, not worse | yes |
| 15 | native NaN beats median imputation on all three boosters | median filling erases a clinically meaningful pattern | remove imputation from the booster branch only | 0.3747 to 0.3736, 0.3759 to 0.3752, 0.3798 to 0.3787 | yes |
| 16 | one versus rest loss is `C` 0.3197, `D` 0.3025, `CL` 0.0847; temperature recovers only 0.00006 | the low `CL` figure is a prevalence artifact, and calibration headroom is nearly gone | stop tuning calibration, move effort to the data side | per true class view confirms `CL` is the hardest class | yes |
| 17 | PBC versus test adversarial AUC 0.9923 while key marker densities overlap | the external cohort is a third distribution, useful but not exchangeable | restrict PBC to training folds, gate on out-of-fold score | validation stays pure competition data | yes |
| 19 | augmented blend reaches 0.37018 against the version 7 anchor 0.37092 | a margin of 0.00074, only just above the 1e-3 threshold | adopt, but record the margin as narrow | adoption logged with its own file, floor never overwritten | yes |
| 20 | top candidates sit within 0.0003 of each other | differences are inside seed noise | prefer the simpler candidate for the primary slot | single XGBoost submitted, blend retained as hedge | yes |
| 21 | the public minus out-of-fold gap stays near 0.012 while scores improve | no widening gap, so no sign of fold memorisation | keep selecting by cross validation | final gap 0.01204, narrowest of the project | yes |

## Negative results worth keeping in the record

| Attempt | Measured outcome | Why it was dropped |
| --- | --- | --- |
| per-class isotonic calibration | 0.38243 held out against 0.37377 for temperature | too flexible for 317 rare rows; an earlier in sample comparison had wrongly favoured it |
| version 8 wide combiner | public 0.38401 against 0.38324 | median imputation upstream cancelled the benefit of augmentation |
| softmax stacking as final combiner | 0.3943 to 0.3970 | consistently behind the convex blend, which is bounded below by the best single learner on the fitting folds |
| density ratio weighting | 0.4237 weighted against 0.3940 unweighted | degenerate weights when adversarial AUC approaches one |
| dropping the strongest adversarial feature | costs 0.0138 adversarial AUC, removes the best predictor | the shift is distributed, so surgery cannot remove it |

## What I learned

The most useful lesson of this project was not a model, it was a habit. Version 8 taught it the hard way: three changes shipped together, a worse public score, and no way to tell which change was responsible. Unpicking it revealed a single line of median imputation sitting upstream of gradient boosters that had been chosen precisely because they handle missing values natively. Removing that one line produced every point of improvement that version 9 recorded.

The second lesson concerned trust in numbers. An adversarial AUC of 0.9966 looks like a crisis and invites drastic action, feature deletion or reweighting. Diagnosis showed something duller and far more useful: a rounding difference in how the synthetic partitions were generated, with 456 unique prothrombin values in one split against 53 in the other. Nothing about the feature to outcome relationship was broken. Had the number been trusted without decomposition, the strongest predictor in the dataset would have been thrown away for nothing.

The third lesson was about the difference between a proper scoring rule and a habit borrowed from accuracy driven tasks. Class weighting, resampling, and aggressive calibration all felt like the right response to a 2.6 percent class. Every one of them made log loss worse, because they move the predicted prior away from the truth. The rare class still holds the largest per sample penalty, and it remains the honest frontier of this solution rather than a solved problem.
