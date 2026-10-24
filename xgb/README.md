# `xgb/` — GPU discrete-time XGBoost (extension)

An extension of [`PennyStock_survival`](https://github.com/Sathapana/PennyStock_survival), kept as its own uv project in the `xgb/` folder of the branch **`PennyStock_survival_xgb`**: the crash hazard of US penny stocks as a **discrete-time hazard fitted with gradient-boosted trees** (XGBoost, `hist` method on a GPU). It answers one question:

> Does a flexible, interaction-capable discrete-time hazard, fitted on **all** development landmarks, add to the level-2 discrete-time hazard (splines, no interactions)?

**The protocol is binding:** `PennyStock_survival/APPROACHES.md` **§9**, committed before any fit (`3527d7b`). It was written after the main project's Phase 6, Phase 8 and Test A had been seen:
- validation and Test A are descriptive here;
- **Test B (forward, evaluated on or after 2027-05-31) is this model's confirmatory test**;
- the extension never changes the main project's H1 selection.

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

A step refuses to run again once its output exists.

## Saved models (reuse)

`validate` writes to `$PENNY_XGB_MODELS` (default `models/`, git-ignored), per event:
- the 3 boosters in XGBoost's own format (`X1_xgb_dth_<event>_seed<s>.ubj`);
- the reference models (B2 recalibrated, both level-2 models) as `joblib` files;
- the validation predictions and their keys.

`manifest.json` lists every file with its SHA-256, the round count, the library versions and the commit; a copy goes to `results/models_manifest.json` (committed). Reload with:

```python
from penny_xgb.run import load_models

models = load_models()  # {(event, model name): fitted model}; device="cpu" forces the CPU
F = models[("E2", "X1_xgb_dth")].predict(frame)  # frame: landmarks with the 22 features
```

XGBoost's model file does not keep the device. `load_models()` puts the boosters back on their training device (GPU) when one is present, where predictions equal the saved ones **exactly**. On a CPU the predictions differ only by float summation noise, at most 1.4e-6 observed (`CROSS_DEVICE_TOLERANCE` = 1e-5).
