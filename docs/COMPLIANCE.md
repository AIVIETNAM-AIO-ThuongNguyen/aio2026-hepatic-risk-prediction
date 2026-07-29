# Compliance and attribution

## 1. Originality declaration

The following declaration is reproduced verbatim from the official report submitted to the organizers.

> We declare that this submission is our own original work. We did not use GPT, ChatGPT, large language models, generative-AI assistants, AI coding assistants, prohibited external data, pretrained models, paid computing resources, hidden test labels, unauthorized collaboration, or copied competition solutions. All permitted external references and code fragments have been properly cited. We understand that false or misleading information may result in disqualification.

## 2. Data usage

| Source | Status | Where it is used |
| --- | --- | --- |
| `aio26_train.csv`, `aio26_test.csv`, `aio26_sample-submission.csv` | provided by the competition, not redistributed here | training, inference, submission formatting |
| `survival::pbc`, 418 patients, public R dataset mirror | external, permitted; raised by the teaching assistant during the sessions | training folds only, never validation folds, never inference |
| hidden test labels | never accessed | not applicable |
| pretrained models or model weights | none used | not applicable |

No paid compute was used. Every recorded run is a Colab CPU session.

## 3. Attribution of consulted material

Two public Kaggle notebooks from the analogous Playground Series episode were read during feature design. Neither was copied. Their influence is limited to the clinical index family, and the specific proposals that were rejected are documented so the boundary is visible.

- `omega11`, medical analysis with added features and XGBoost: <https://www.kaggle.com/code/omega11/medical-analysis-added-21-features-xgb>. Adopted in spirit: ratio and product features built on bilirubin, albumin, and prothrombin time. Rejected: a full Mayo risk score, because its coefficients and unit conventions are easy to misapply, and a PCA block over low importance columns, because it removes interpretability for a marginal gain.
- `yaaangzhou`, exploratory analysis and modeling: <https://www.kaggle.com/code/yaaangzhou/pg-s3-e26-eda-modeling>. Adopted in spirit: the missingness first exploratory ordering. Rejected: a diagnosis date feature derived from age minus follow up time, as outcome adjacent.

Clinical scores are implemented from the published literature, not from competition code.

## 4. References

1. Competition page, AIO 2026 hepatic risk outcome prediction: <https://www.kaggle.com/t/f3fceb18b63e4066a08218baccc320fe>
2. Therneau T, Grambsch P. Modeling Survival Data. Springer, 2000. Source of the `survival::pbc` cohort.
3. Public mirror of the cohort: <https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbc.csv>
4. Silvey S, Bajaj JS. Machine learning models for outcome prediction in cirrhosis. Gastroenterology, 2025. DOI 10.1053/j.gastro.2025.07.015. Reported RandomForest AUROC 0.815 against MELD-Na 0.697.
5. Ahn JC, Rattan P, Simonetto DA. Interpretable machine learning in hepatology. JHEP Reports, 2025. DOI 10.1016/j.jhepr.2025.101356. Reported AUC 0.933.
6. ALBI grade in primary biliary cholangitis. Digestive Diseases, 2023;41:946-956. DOI 10.1159/000531557.
7. Josse J, Prost N, Scornet E, Varoquaux G. On the consistency of supervised learning with missing values. 2019. Theoretical basis for routing NaN natively inside trees instead of imputing.
8. Akiba T, Sano S, Yanase T, Ohta T, Koyama M. Optuna: a next-generation hyperparameter optimization framework. KDD, 2019.

## 5. Scope limits of this repository

The modeling target is a competition metric on a synthetically generated dataset. Nothing here is a clinical decision tool. `Followup_Days` is outcome adjacent under censoring and would have to be removed before any prognostic claim, and the outcome definitions collapse transplant and death into separate labels without modeling the competing risk structure that a survival analysis would require.
