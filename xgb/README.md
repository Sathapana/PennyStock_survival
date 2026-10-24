# `xgb/` — GPU discrete-time XGBoost (extension)

An extension of [`PennyStock_survival`](https://github.com/Sathapana/PennyStock_survival), kept as its own uv project in the `xgb/` folder of the branch **`PennyStock_survival_xgb`**: the crash hazard of US penny stocks as a **discrete-time hazard fitted with gradient-boosted trees** (XGBoost, `hist` method on a GPU). It answers one question:

> Does a flexible, interaction-capable discrete-time hazard, fitted on **all** development landmarks, add to the level-2 discrete-time hazard (splines, no interactions)?

**The protocol is binding:** `PennyStock_survival/APPROACHES.md` **§9**, committed before any fit (`3527d7b`). It was written after the main project's Phase 6, Phase 8 and Test A had been seen:
- validation and Test A are descriptive here;
- **Test B (forward, evaluated on or after 2027-05-31) is this model's confirmatory test**;
- the extension never changes the main project's H1 selection.

## Results (2026-10-24; probe to validate on Colab Tesla T4 at `b53ac63`, Test A locally on CPU at `9b07a32` with the saved models; trials 1–14 in `xgb/trials_log.csv`)

**Status:** probe, tune, develop, validate and Test A are done. **Test B** (evaluated on or after 2027-05-31) is the confirmatory test. Validation and Test A are **descriptive**: this model was added after Phase 6, Phase 8 and Test A had been seen (§9).

- **Probe:** 0.06 s per boosting round on 217k landmarks. Upper bound for all steps: about 2.3 h for both events.
- **Tuning (development, 2021–22 tune-test):** shallow trees win for both events.

  | Event | Chosen configuration | Rounds | Tune-test Brier at 20 |
  |---|---|---|---|
  | E1 | depth 3, min_child_weight 20 | 190 | 0.07862 |
  | E2 | depth 3, min_child_weight 100 | 770 | 0.20047 |

  Depth-6 trees stop early (86–213 rounds) and score worse.

IPCW Brier at 20, differences with 95% month-block CIs, calibration slope:

| Event | Period | XGBoost Brier | Δ vs B2 (recal.) | Δ vs selected level 2 | Slope | vs B2 (§7.3) | Beats level 2 (§2.5) |
|---|---|---|---|---|---|---|---|
| E1 | Development walk-forward 2018–22 | 0.08929 | −0.00094 [−0.00170, −0.00022] | −0.00022 [−0.00090, +0.00036] | 0.91 | (reported) | (reported) |
| E1 | **Validation 2023–24** | **0.07414** | **−0.00164 [−0.00258, −0.00083]** | **−0.00076 [−0.00112, −0.00038]** | **0.88** | **yes** | **yes** |
| E2 | Development walk-forward 2018–22 | 0.16938 | −0.00594 [−0.00922, −0.00285] | −0.00591 [−0.00941, −0.00300] | 0.69 | (reported) | (reported) |
| E2 | **Validation 2023–24** | **0.17762** | **−0.00848 [−0.01061, −0.00657]** | **−0.00459 [−0.00627, −0.00308]** | **0.98** | **yes** | **yes** |
| E1 | **Test A 2025-02-03 → 2026-09-23** | **0.05981** | **−0.00117 [−0.00163, −0.00065]** | **−0.00051 [−0.00096, −0.00013]** | **0.82** | **yes** | **yes** |
| E2 | **Test A 2025-02-03 → 2026-09-23** | **0.20155** | **−0.01325 [−0.01707, −0.00923]** | **−0.00679 [−0.00905, −0.00471]** | **0.94** | **yes** | **yes** |

The selected level-2 models are the E1 stratified Cox and the E2 discrete-time hazard.
- **Validation:** they score 0.07490 (slope 0.75) and 0.18221 (slope 0.97).
- **Test A:** 0.06033 (slope 0.64) and 0.20835 (slope 1.09).

The reference models reproduce the main project's numbers exactly: maximum |Δ Brier| vs Phase 6 validation = 7e-14, vs the main Test A run = 1.1e-13.

Test A uses the saved validate-step fits, unchanged (102,248 landmarks per event, the main project's split).

**Reading.** On validation, and again on Test A, this is the only model that passes the §7.3 rule against B2 **and** beats level 2 for **both** events. On Test A:
- **E1:** the slope (0.82) is just inside the band, where the Phase 6 Cox is at 0.64.
- **E2:** the gain over B2 is 6.2% of the Brier score, against 3.0% for level 2.

On validation: For E1, the primary event, its slope (0.88) is inside the band where the Phase 6 Cox failed (0.75), and it nearly doubles the gain over B2 (1.8x). For E2, the gain over B2 is 4.6% of the Brier score, against 2.1% for level 2. The development slope for E2 (0.69) did not carry over to validation (0.98).

**What drives it.** SHAP contributions (`results/shap_importance.csv`) show that E1 is driven by σ, the bar k, distance to the 200-day average, the 10/60-day volatility ratio and the market regime. E2 is driven by k, σ, distance to the 200-day average, Bollinger width, recent extreme moves and breakouts.

**Power at Test B.** A 6-month test gives a standard error of the Brier difference of about 0.0007 for E1 and 0.0015–0.0036 for E2. The validation gains are about 2 SE (E1) and 2–6 SE (E2).

**Saved models:** 3 boosters per event, the reference models, the validation predictions and their keys, in `MyDrive/penny_xgb_models/`. The manifest is in `results/models_manifest.json`. The reload check passed: the difference on the GPU is 0.0, and on the CPU at most 1.4e-6 of float noise.

## How it relates to the main project

| | |
|---|---|
| **Data** | The Phase 7 input bundles exported by the main project (`dev_E1/E2`, `val_E1/E2`, `bundle.json`; SHA-256 checked on load). The raw data never comes here. |
| **Code** | `penny_hazard` is the **enclosing repository** (editable path dependency `..`), used for metrics, B2, the level-2 models and the comparison rules. |
| **Log** | This project keeps its **own** `xgb/trials_log.csv`, separate from the main project's. Each trial records the commit. |

## Layout

| Path | Content |
|---|---|
| `src/penny_xgb/model.py` | `DiscreteTimeXGB`: person-period rows, 22 features + k, `binary:logistic`; `predict` returns F(k), k = 1..20 |
| `src/penny_xgb/data.py` | Bundle loading with checksums, provenance (both commits) |
| `src/penny_xgb/run.py` | `probe` → `tune` → `develop` → `validate` (each once); `load_models()` to reuse saved models |
| `tests/test_model.py` | Synthetic tests (CPU) |
| `notebooks/xgb_colab.ipynb` | Colab GPU notebook driving the steps (draft, not executed) |

## Setup

**Local (tests on CPU):**

```bash
git switch PennyStock_survival_xgb
cd xgb
uv sync
uv run pytest
```

**Colab (GPU runtime, T4 or better): use the notebook `xgb/notebooks/xgb_colab.ipynb`.** It clones the branch at a pinned commit, installs the locked versions, runs each step through `penny_xgb.run` with step switches, keeps the results and the trial log on Drive (so the run-once guards survive a runtime reset), saves the models and checks that they reload. The same steps from a shell, without the notebook:

```bash
cd /content
git clone https://github.com/Sathapana/PennyStock_survival.git
cd PennyStock_survival && git checkout <commit on branch PennyStock_survival_xgb>
cd xgb
pip install -q uv && uv sync
export PENNY_BUNDLE=/content/drive/MyDrive/penny_hazard_flex       # the uploaded bundle files
export PENNY_XGB_MODELS=/content/drive/MyDrive/penny_xgb_models    # saved models survive the runtime
uv run python -m penny_xgb.run probe --device cuda
```

## Steps (each once, clean tree)

| Step | Sees | Output |
|---|---|---|
| `probe` | Nothing (timing only) | `results/probe.json`: seconds per round, upper-bound hours |
| `tune` | Development only (tune-train / tune-test) | `results/tuning.csv`, `chosen.json` (configuration and round count per event), `shap_importance.csv` |
| `develop` | Development walk-forward 2018–2022 | `results/develop_summary.csv` |
| `validate` | Validation, **once** (upload `val_*` only now) | `results/validation_summary.csv`; **all final models saved** (below) |
| `export-test-a` | Nothing (writes data). **Local only**, because it needs the main project's data. | `test_a_E1/E2.parquet` in the bundle folder, recorded in `bundle_test_a.json`; `results/test_a_inputs.json` |
| `test-a` | Test A 2025-02-03 → 2026-09-23, **once, descriptive only** (§9.5) | `results/test_a_summary.csv`, `test_a_outputs.json`; predictions in the models folder |

A step refuses to run again once its output exists.

**Test A reuses the saved models.** It does not refit: per `PROJECT.md` §7.4, the same development fits serve the tests, so `test-a` loads the validate-step models (checksums verified) and evaluates them as fitted.
- **Rows:** Test A uses the main project's own split (`holdout.test_split`), so the rows are those of the main Test A run, and B2 and level 2 must reproduce its numbers exactly. The step prints the gap.
- **Device:** with `--device cuda` the boosters run on the GPU if one is present, otherwise on the CPU. On the CPU the difference is float noise below 1e-5.
- **Local run:**

  ```bash
  uv run python -m penny_xgb.run export-test-a
  uv run python -m penny_xgb.run test-a --device cpu
  ```

## Saved models (reuse)

`validate` writes to `$PENNY_XGB_MODELS` (default `models/`, git-ignored), per event:
- the 3 boosters in XGBoost's own format (`X1_xgb_dth_<event>_seed<s>.ubj`);
- the reference models (B2 recalibrated, both level-2 models) as `joblib` files;
- the validation predictions and their keys.

`manifest.json` lists every file with its SHA-256, the round count, the library versions and the commit; a copy goes to `results/models_manifest.json` (committed). Reload with:

```python
from penny_xgb.run import load_models

models = (
    load_models()
)  # {(event, model name): fitted model}; device="cpu" forces the CPU
F = models[("E2", "X1_xgb_dth")].predict(frame)  # frame: landmarks with the 22 features
```

XGBoost's model file does not keep the device. `load_models()` puts the boosters back on their training device (GPU) when one is present, where predictions equal the saved ones **exactly**. On a CPU the predictions differ only by float summation noise, at most 1.4e-6 observed (`CROSS_DEVICE_TOLERANCE` = 1e-5).
