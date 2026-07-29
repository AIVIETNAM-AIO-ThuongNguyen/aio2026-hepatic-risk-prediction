# Data

## 1. What is not in this repository

The competition CSV files are not committed. They are distributed under the competition rules and redistribution is not ours to grant. The external cohort file is not committed either, since it is a one line download from a public mirror. Keeping them out also keeps the repository small and the history clean.

Expected layout once you have the files locally:

```
<BASE_DIR>/
├── data/
│   ├── aio26_train.csv
│   ├── aio26_test.csv
│   ├── aio26_sample-submission.csv
│   └── pbc.csv
└── outputs/            created by the notebook
```

The notebook resolves `BASE_DIR` from Google Drive when running on Colab and falls back to the current directory otherwise. Edit that one cell if your paths differ.

## 2. Competition files

| File | Shape | Notes |
| --- | --- | --- |
| `aio26_train.csv` | 12000 rows, 20 columns | includes `id` and the `Status` target |
| `aio26_test.csv` | 10000 rows, 19 columns | no target |
| `aio26_sample-submission.csv` | 10000 rows, 4 columns | `id`, `Status_C`, `Status_CL`, `Status_D` |

`id` runs 1 to 14999 in train and 15000 to 24999 in test, with no overlap. The sample file carries the same `id` order as the test file, so submissions are written by copying that order rather than by sorting.

### 2.1 Target

| Class | Meaning | Count | Share |
| --- | --- | --- | --- |
| `C` | censored, alive at last follow up | 8151 | 67.9 percent |
| `D` | death | 3532 | 29.4 percent |
| `CL` | censored after liver transplant | 317 | 2.6 percent |

### 2.2 Missingness, training partition

| Column | Missing percent |
| --- | --- |
| `Edema_Status` | 92.1 |
| `Triglyceride_Level` | 55.8 |
| `Cholesterol_Level` | 55.5 |
| `Copper_Level` | 43.8 |
| `AST_Level` | 43.2 |
| `Alkaline_Phosphatase` | 43.2 |
| `Treatment_Assignment` | 43.1 |
| `Ascites` | 43.1 |
| `Liver_Enlargement` | 43.1 |
| `Spider_Angioma` | 43.1 |
| `Platelet_Count` | 3.7 |
| `Prothrombin_Time` | 0.1 |
| all others | 0 |

### 2.3 Two quirks worth knowing before you model

`Patient_Age_Days` contains physiologically impossible values in train, up to 189456 days, roughly 518 years, while test tops out at 34306 days. Only one training row exceeds the test maximum, so this is not the source of the adversarial separation. The fix is a fixed clip of derived age to 18 to 95 years.

`Prothrombin_Time` has 456 unique values in train against 53 in test, with minima of 8.92 and 5.70. This resolution mismatch is the mechanism behind the high adversarial AUC. See `METHODOLOGY.md` section 8.

`Treatment_Assignment` carries a `Not_Assigned` level in 18 training rows that never appears in test. Rare level merging handles it.

## 3. External cohort

The competition data was synthetically generated from the Mayo Clinic primary biliary cholangitis trial, distributed as `survival::pbc`, 418 patients. Its use as extra training data was raised by the teaching assistant during the sessions, so it is permitted, and it is cited in the report.

Download:

```bash
curl -L -o data/pbc.csv \
  https://vincentarelbundock.github.io/Rdatasets/csv/survival/pbc.csv
```

Mapping notes, because the schemas differ:

- age is recorded in **years** in the original file and in **days** in the competition file, so it is multiplied by 365.25;
- `status` is coded 0, 1, 2 and maps to `C`, `CL`, `D` respectively, giving `C` 232, `D` 161, `CL` 25;
- categorical strings are mapped onto the exact value sets present in the competition file, and the notebook prints `train[col].unique()` next to the mapping table so the alignment can be checked rather than assumed;
- after mapping, the frame carries all 418 rows and expands to the same 62 engineered columns as the competition data, with no infinities and no silently created NaN;
- the outcome mix differs from the competition prior, `C` 0.555, `CL` 0.060, `D` 0.385 against `C` 0.679, `CL` 0.026, `D` 0.294, which is one more reason the cohort is restricted to training folds.

An adversarial separator distinguishes mapped PBC rows from competition test rows at AUC 0.9923. PBC is therefore treated as a third distribution: useful signal, not an exchangeable sample, admitted only if the out-of-fold score improves past the gate margin.

## 4. Leakage note

`Followup_Days` is outcome adjacent by construction, because observation time and event time are entangled under censoring. It was kept, since the metric is defined on the given split and the column exists in both partitions, but it is flagged in the limitations section of the report and would have to be removed before any clinical claim.
