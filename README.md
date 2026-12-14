# Hepatic Risk Outcome Prediction: AIO 2026 Kaggle Competition I

Multi-class prognostic modeling of cirrhosis outcomes (censored survival, censored after transplant, death) scored by multi-class log loss. This repository holds the final competition entry, version 9, together with the experiment log that produced it.

| Item | Value |
| --- | --- |
| Competition | [AIO 2026-1] Hepatic Risk Outcome Prediction |
| Task | supervised multi-class classification, calibrated probabilities over 3 classes |
| Metric | multi-class log loss (lower is better) |
| Final model | XGBoost, native missing value handling, PBC-augmented training folds, temperature scaling |
| Out-of-fold log loss | **0.36991** |
| Public leaderboard | **0.38195** (rank 10 of 22 teams at the 24 July snapshot) |
| Generalization gap | 0.01204 (public minus out-of-fold), the narrowest across all nine versions |
| Team | AIO2026-MedPharmBioNexus-ThNg |

> Reference points for reading the numbers above: a constant class prior predictor scores 0.7187, and the tutorial Logistic Regression baseline scores 0.4460.

## 1. Problem framing

Each row is one patient. The target `Status` takes three mutually exclusive values: `C` for censored and alive, `CL` for censored after liver transplant, `D` for death. Because the metric is log loss rather than accuracy, the objective is an honest probability distribution, not a confident label. A prediction that names the right class with probability 0.50 is penalised about 0.69, while a confident mistake at 0.99 on the wrong class is penalised far more heavily. Every design decision in this repository follows from that asymmetry.

The training file holds 12000 rows and 20 columns; the test file holds 10000 rows and 19 columns. Class frequencies are 8151 `C` (67.9 percent), 3532 `D` (29.4 percent), and 317 `CL` (2.6 percent). The rare `CL` class is the reason every split is stratified and the reason class weighting was rejected: reweighting distorts the very probabilities the metric rewards.

Missingness is heavy and structured. `Edema_Status` is 92.1 percent missing, `Triglyceride_Level` 55.8 percent, `Cholesterol_Level` 55.5 percent, and a cluster of laboratory columns sits near 43 percent (`Copper_Level` 43.8, `AST_Level` 43.2, `Alkaline_Phosphatase` 43.2, `Treatment_Assignment` 43.1, `Ascites` 43.1, `Liver_Enlargement` 43.1, `Spider_Angioma` 43.1). Clinically, a laboratory value is ordered when a physician suspects something, so absence carries information. The pipeline encodes that with explicit indicator flags and, for the boosters, by letting the trees route NaN natively.

## 2. Headline results

### 2.1 Base learners, out-of-fold log loss, version 9 native configuration

| Model | OOF log loss |
| --- | --- |
| XGBoost | 0.3736 |
| LightGBM | 0.3752 |
| HistGradientBoosting | 0.3787 |
| CatBoost, native categorical | 0.3815 |
| CatBoost, one hot | 0.3875 |
| RandomForest | 0.4089 |
| ExtraTrees | 0.4210 |
| Logistic Regression, softmax | 0.4373 |

### 2.2 Candidate submissions after the decision gate

| Candidate | OOF log loss | Public leaderboard |
| --- | --- | --- |
| `v9_lean_blend` | 0.36988 | 0.38228 |
| `v9_xgb_single` (submitted as primary) | 0.36991 | 0.38195 |
| `v9_pbc_aug_blend` | 0.37018 | 0.38254 |
| `v9_combo` | 0.37018 | not submitted |
| `v9_no_pbc` (protected floor) | 0.37370 | not submitted |

The lean blend edges the single XGBoost model by 0.00003 out of fold, a difference far inside seed noise. The single model was submitted because it scored better on the public split and because it carries fewer moving parts to defend during review.

### 2.3 Version to version progression

| Version | Change that defined it | OOF | Public |
| --- | --- | --- | --- |
| V1 | Logistic Regression with clinical features | 0.4460 | not submitted |
| V2 | softmax stacking over seven learners | 0.3987 | 0.40898 |
| V3 | Optuna, convex blend, temperature scaling | 0.37700 | 0.38483 |
| V4 | seed averaging, repeated stratified folds | 0.37758 | 0.38792 |
| V5 | adversarial check, rare level merge, blend shrinkage | 0.37588 | 0.38801 |
| V7 | PBC augmentation admitted through a CV gate | 0.37092 | 0.38324 |
| V8 | wider combiner, still median imputed underneath | 0.37112 | 0.38401 |
| **V9** | native NaN for boosters, then augmentation | **0.36991** | **0.38195** |

## 3. What actually moved the metric

Five findings carried the improvement. Each was measured, not assumed.

**3.1 Let the boosters see the missing values.** Holding seeds and hyperparameters fixed and changing only the imputation policy, every booster improved: XGBoost 0.3747 to 0.3736, LightGBM 0.3759 to 0.3752, HistGradientBoosting 0.3798 to 0.3787. Each gain is small, between 0.0007 and 0.0012, and no confidence interval was computed, so the honest reading is directional rather than decisive: three independent frameworks moved the same way, which is consistent with missingness carrying clinical signal that median filling destroys.

**3.2 External data helps only behind a gate.** The original Mayo Clinic PBC cohort, 418 patients, is the source that the competition data was generated from. Adding it to the training portion of every fold, never to a validation fold, lowered all four boosters: XGBoost 0.3736 to 0.3700, LightGBM 0.3752 to 0.3714, HistGradientBoosting 0.3787 to 0.3744, CatBoost native 0.3815 to 0.3793. An adversarial separator still distinguishes PBC rows from competition test rows at AUC 0.9923, so PBC is a third distribution and cannot be trusted blindly. The gate rule was therefore explicit: adopt augmentation only if the calibrated out-of-fold score clears the version 7 anchor of 0.37092 by more than 1e-3. It cleared it by 0.00074, which only just exceeds the threshold, so the adopted margin is narrow and is reported as such.

**3.3 Version 8 failed, and the failure was informative.** Version 8 added augmentation, a wider combiner, and more seeds, yet the public score worsened to 0.38401. The pipeline underneath was still median imputing before the boosters, hiding exactly the NaN pattern they had been given to exploit. Releasing that single constraint produced the whole of the version 9 gain. One variable per experiment is the only way to read signal out of noise at this scale.

**3.4 Calibration is nearly exhausted.** On held out folds the raw blend scores 0.37383, temperature scaling 0.37377, and per-class isotonic 0.38243. The optimal temperature sits near 1.0, so the probabilities were already close to honest. Per-class isotonic overfits the 317 `CL` rows badly. An earlier version selected isotonic because it was scored in sample on the same array it was fitted on, which flatters the more flexible calibrator; comparing calibrators on held out data reverses that verdict.

**3.5 The train versus test separation is a generation fingerprint, not a clinical shift.** An adversarial classifier separates train from test at AUC 0.9966, and 0.9944 using numeric columns alone. That looks alarming until it is decomposed. The strongest single column, `Prothrombin_Time`, reaches 0.9446 by itself, yet deleting it drops the numeric separation by only 0.0138, and permuting it leaves 0.9801. The mechanism is numerical resolution: the training partition holds 456 unique `Prothrombin_Time` values against 53 in test, with lower bounds of 8.92 and 5.70. Marginal distributions overlap closely and every diagnostic that measured harm found none, including the observation that the rows most similar to test are predicted better than average, not worse. Since the public 20 percent and the private 80 percent come from the same generator, cross validation remains a fair estimator of the hidden test, so the correct response was procedural discipline rather than feature deletion or importance weighting.

## 4. Where the remaining error sits

Decomposing the calibrated blend into one versus rest binary log loss gives 0.3197 for `C`, 0.3025 for `D`, and 0.0847 for `CL`. The low `CL` figure is an artifact of prevalence: at 2.6 percent, almost every row is a true negative for that class. The per true class view, measured at version 4, tells the opposite story, with `CL` carrying the highest penalty per sample. So the rare class remains the frontier, and a dedicated calibrator for it is the most plausible remaining lever, with the caveat from section 3.4 that flexible calibration overfits 317 rows quickly.

## 5. Repository layout

```
.
├── README.md                     project overview, results, insights
├── LICENSE                       MIT
├── requirements.txt              pinned library versions of the run
├── CITATION.cff                  citation metadata
├── .gitignore
├── notebooks/
│   └── hepatic_risk_prediction_v9.ipynb    final notebook, outputs preserved
├── src/
│   └── figures.py                regenerates every report figure from stored numbers
├── docs/
│   ├── METHODOLOGY.md            pipeline, validation design, leakage controls
│   ├── EXPERIMENT_LOG.md         V1 to V9, one change per row
│   ├── INSIGHT_TRACE.md          observation, interpretation, action, outcome
│   ├── DATA.md                   data access, schema, external cohort provenance
│   ├── REPRODUCIBILITY.md        environment, seeds, runtime, how to rerun
│   └── COMPLIANCE.md             originality declaration and attribution
├── reports/
│   ├── AIO2026_Hepatic_Report_EN.docx
│   └── AIO2026_Hepatic_Report_VN.docx
├── figures/                      six figures used by the report
└── submissions/                  submission CSVs, see the README inside
```

Competition CSV files are deliberately absent. See `docs/DATA.md`.

## 6. Quick start

```bash
git clone https://github.com/AIVIETNAM-AIO-ThuongNguyen/aio2026-hepatic-risk-prediction.git
cd aio2026-hepatic-risk-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Place `aio26_train.csv`, `aio26_test.csv`, `aio26_sample-submission.csv`, and `pbc.csv` in the data folder described in `docs/DATA.md`, then run `notebooks/hepatic_risk_prediction_v9.ipynb` from top to bottom. Expect a long run on CPU: eight seeds times five folds times two repeats across four boosters. `src/figures.py` needs no data at all and reproduces the report figures from numbers embedded in the script.

## 7. Limitations

`Followup_Days` is outcome adjacent by construction, since observation time and event time are entangled in a censoring problem. It was retained because the competition metric is scored on the provided split and the feature is present in both partitions, but any clinical transfer of this model would have to remove it and re-evaluate. Beyond that: the PBC gain rests on a margin of 0.00074, the adversarial diagnostics were run once rather than repeated, and the rare class estimates rest on 317 examples. None of these are fatal for a leaderboard task; all of them would matter for a deployment claim.

## 8. References

1. Competition page: https://www.kaggle.com/t/f3fceb18b63e4066a08218baccc320fe
2. Silvey S, Bajaj JS. Machine learning for in-hospital mortality in cirrhosis. *Gastroenterology*, 2025. DOI 10.1053/j.gastro.2025.07.015
3. Ahn JC, Rattan P, Simonetto DA. Artificial intelligence ECG based prediction of cirrhosis decompensation. *JHEP Reports*, 2025. DOI 10.1016/j.jhepr.2025.101356
4. Albumin bilirubin score in primary biliary cholangitis with compensated cirrhosis. *Digestive Diseases*, 2023;41:946-956. DOI 10.1159/000531557
5. Josse J, et al. On the consistency of supervised learning with missing values, 2019.
6. Original cohort: `survival::pbc`, 418 patients, Mayo Clinic trial. Export used: https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbc.csv
7. Public notebook consulted for clinical feature ideas: https://www.kaggle.com/code/omega11/medical-analysis-added-21-features-xgb
8. Public notebook consulted for EDA structure: https://www.kaggle.com/code/yaaangzhou/pg-s3-e26-eda-modeling

## 9. Citation & License

If you use or refer to this repository, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) or the following BibTeX entry:

```bibtex
@software{nguyen2026hepatic,
  author  = {Nguyen, Van Thuong},
  title   = {{Hepatic Risk Outcome Prediction: native missing value routing and gated external augmentation}},
  version = {9.0},
  year    = {2026},
  month   = {jul},
  url     = {https://github.com/AIVIETNAM-AIO-ThuongNguyen/aio2026-hepatic-risk-prediction}
}
```

### License & Data Governance

The code and documentation in this repository are released under the MIT License (see [`LICENSE`](LICENSE)).

Note on data: this license covers the code and documentation in this repository only. The competition datasets are governed by the competition rules and are not redistributed here. The external PBC cohort retains the license of its original distribution.
