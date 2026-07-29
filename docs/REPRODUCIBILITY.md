# Reproducibility

## 1. Environment of the recorded run

Google Colab, CPU runtime, Python 3.12.13.

| Library | Version |
| --- | --- |
| numpy | 2.0.2 |
| pandas | 2.2.2 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| xgboost | 3.3.0 |
| lightgbm | 4.6.0 |
| catboost | 1.2.10 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| optuna | used for the search phase only, results frozen as constants |

The notebook prints these versions in its imports cell, so the stored outputs can be checked against any later run.

## 2. Determinism

| Setting | Value |
| --- | --- |
| `SEEDS` | 42, 2026, 7, 2025, 13, 99, 2024, 777 |
| `N_SPLITS` | 5 |
| `N_REPEATS` | 2 |
| `FAST_MODE` | False |
| `RARE_MIN_COUNT` | 25 |
| `SHRINK` | 0.3 |
| `MARGIN` | 1e-3 |
| `CLASS_ORDER` | `C`, `CL`, `D` |
| `NATIVE_NAN_KINDS` | histgbm, xgb, lgbm |
| `STRONG_BOOSTERS` | xgb, lgbm, histgbm, catboost_native |
| `FEATURE_COLUMNS` | 62 |

The modeling pipeline is deterministic given these seeds. One exception is documented honestly: the adversarial validation helper reseeds itself, so its AUC moves in the third or fourth decimal between runs. Observed values were 0.9966 and 0.9960 for train versus test, and 0.9923 and 0.9909 for PBC versus test. That variation does not touch any modeling number and does not change any conclusion.

Hyperparameters are frozen constants in the notebook rather than a live Optuna search. This keeps the final run reproducible and auditable, at the cost of not re-deriving the search. The search ranges are documented in `METHODOLOGY.md` section 9.

## 3. How to rerun

1. Obtain the four CSV files as described in `DATA.md`.
2. Install `requirements.txt`, or run on Colab where most of the stack is preinstalled and only CatBoost needs a pip install.
3. Open `notebooks/hepatic_risk_prediction_v9.ipynb` and set `BASE_DIR` in the setup cell.
4. Run all cells in order. Nothing depends on out of order execution.
5. Expect a long CPU run. Eight seeds times five folds times two repeats, across four boosters plus three reference learners, twice over, once without PBC and once augmented.
6. Read the decision gate cell output. It prints every candidate, the bar to beat, the best challenger, and whether the version 7 anchor was cleared.
7. Submission files land in the outputs folder.

`src/figures.py` is independent of the data. It embeds the verified numbers and writes six PNG files into `figs/`:

```bash
python src/figures.py
```

## 4. Expected numbers

If a rerun reproduces the environment above, these are the values to check first.

| Checkpoint | Expected |
| --- | --- |
| feature matrix | 12000 by 62 for train, 10000 by 62 for test |
| PBC frame after mapping | 418 rows, 62 columns |
| base learners, native | xgb 0.3736, lgbm 0.3752, histgbm 0.3787, catboost_native 0.3815 |
| no-PBC blend, calibrated | 0.37370 |
| augmented blend, calibrated | 0.37018 |
| best challenger | `v9_lean_blend` 0.36988 |
| primary submission | `v9_xgb_single`, out of fold 0.36991 |
| mean predicted probabilities | `C` 0.677, `CL` 0.026, `D` 0.298 |

## 5. Notebook integrity

The committed notebook keeps its executed outputs on purpose, so a reviewer can read the recorded numbers without a multi hour rerun. Two consequences follow. The file is large, around 2 MB, and `print` statements must never be edited after execution, since that silently desynchronises source from stored output. A check of that invariant is easy to script:

```python
import json, re
nb = json.load(open("notebooks/hepatic_risk_prediction_v9.ipynb"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    out = "\n".join(
        "".join(o.get("text", []))
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream"
    )
    if not out:
        continue
    for m in re.finditer(r'print\(([^\n]*)\)', "".join(c["source"])):
        for lit in re.findall(r'"([^"]{8,})"', m.group(1)):
            head = re.split(r'%[-0-9.+]*[sdfg]|\{', lit)[0].strip()
            if len(head) >= 8 and head not in out:
                print("cell", i, "drift:", head)
```
