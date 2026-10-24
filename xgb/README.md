# `xgb/` — GPU discrete-time XGBoost (extension)

An extension of [`PennyStock_survival`](https://github.com/Sathapana/PennyStock_survival), kept as its own uv project in the `xgb/` folder (developed on the branch `PennyStock_survival_xgb`, merged into `main` on 2026-10-24): the crash hazard of US penny stocks as a **discrete-time hazard fitted with gradient-boosted trees** (XGBoost, `hist` method on a GPU). It answers one question:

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

## Conclusion and perspective

> Everything below rests on validation and Test A, which are **descriptive** for this model (§9.5). It was added after those periods had been seen, so the conclusions are hypotheses that **Test B** (evaluated on or after 2027-05-31) can confirm or reject.

### What this experiment tells us

**1. The features carry signal that the additive level-2 models leave unused.** Shallow boosted trees (depth 3) beat the selected level-2 model on **both** events and **both** out-of-sample periods, with every 95% CI below 0. The gain shows up on all three axes:

| | E1 validation | E1 Test A | E2 validation | E2 Test A |
|---|---|---|---|---|
| Brier at 20: XGBoost vs level 2 | −0.00076 (−1.0%) | −0.00051 (−0.8%) | −0.00459 (−2.5%) | −0.00679 (−3.3%) |
| Uno's C: XGBoost / level 2 / B2 | 0.671 / 0.648 / 0.627 | 0.682 / 0.655 / 0.638 | 0.679 / 0.663 / 0.648 | 0.689 / 0.671 / 0.662 |
| Calibration slope: XGBoost / level 2 | 0.88 / 0.75 | 0.82 / 0.64 | 0.98 / 0.97 | 0.94 / 1.09 |

- **Ranking:** about +0.02 in C over level 2, and +0.03–0.04 over B2.
- **Probability quality:** the Brier score improves.
- **Calibration:** for E1, the slope moves into the [0.8, 1.2] band, where the stratified Cox fails.
- **Interaction depth:** depth-6 trees did worse, so the gain comes from **low-order interactions and non-linearities**, not from deep feature combinations. Examples: σ together with the volatility ratio, distance to the 200-day average, recent extreme moves.

**2. Volatility still does most of the work, and E1 is barely predictable at all.** The table splits the Brier improvement over the constant Kaplan-Meier forecast (B0) into layers: B0 → B2 (volatility forecast) → selected level 2 → XGBoost.

| | Brier skill of XGBoost vs B0 | Share from B2 | Share from level 2 | Share from XGBoost |
|---|---|---|---|---|
| E1 validation | 3.5% | 39% | 32% | 28% |
| E1 Test A | 4.3% | 56% | 24% | 19% |
| E2 validation | 13.3% | 69% | 14% | 17% |
| E2 Test A | 21.4% | 76% | 12% | 12% |

- **E2 (a 30% crash):** genuinely predictable. Most of the skill is volatility; the features add about a quarter, and boosting roughly doubles the features' contribution.
- **E1 (volatility-scaled crash):** the best model improves on the constant base rate by only **3.5–4.3%**. Once the threshold is scaled by σ, little is left to predict, and the features earn a large share of a very small total.

**3. This refines the main project's E1 conclusion.** The main report states "H0 stands for E1": no interpretable model beat B2 with a calibrated forecast. Here a flexible model does, descriptively, on two periods. A plausible reading is that the main E1 failure is partly about **model form** (the proportional-hazards Cox, additive splines) and not only a lack of signal. The absolute gain is tiny either way, so the practical conclusion for E1 is unchanged: it is almost unpredictable beyond its base rate.

**4. Level drift remains, though it is smaller.** The E2 event rate keeps rising: 24% in development, 28% in validation, 37% on Test A. Models fitted on 2016–2022 under-predict it. On Test A, XGBoost predicts 33.2% on average against 36.8% observed, closer than B2 (30.1%) and level 2 (31.9%), but still short. Flexible models do not remove the need to address drift.

### Is the improvement worth the training?

**Training cost: negligible.**
- Tuning all 8 configurations took about 2.5 minutes on a T4 (16–25 s per fit). Develop and validate take minutes. Scoring Test A took 52 s on a laptop CPU.
- The boosters are 0.2–0.9 MB each, and prediction runs at about 0.2 s per 20,000 landmarks.
- For comparison, a single random-survival-forest fit at the protocol settings was estimated at 1–4 hours (Phase 7 probe).

**The real costs lie elsewhere:**
- **Interpretability:** no coefficients or hazard ratios. Explanations need SHAP, which is descriptive and shares credit between correlated features.
- **More moving parts:** an extra dependency, a GPU for comfortable tuning, and tiny GPU-vs-CPU differences (≤ 1.4e-6, harmless).
- **Evidential cost:** the model was added after the results were seen. It adds comparisons, and none of its gains can be claimed before Test B.

**Benefit, per use:**

| Use | Verdict |
|---|---|
| **E2 probabilities** for risk control | **Worth it.** The gain over level 2 is 2.5–3.3% of the Brier score and 2–6 standard errors of what Test B resolves, replicated on two periods, with better calibration and ranking, at almost no cost. It is the best available E2 model. |
| **E1 probabilities** | **Marginal.** The Brier gain over level 2 (0.0005–0.0008) is about one Test B standard error (≈ 0.0007), so Test B probably cannot tell it from level 2. Its value is the **calibrated slope**. It is cheap enough to carry along, but not a reason to prefer E1 forecasting. |
| **Money** | **Unproven.** Every overlay book lost money (main project, Phase 8 and Test A). The models locate where tail losses concentrate; they do not make the universe profitable. Whether XGBoost's sharper E2 ranking improves the overlay's tail-risk reduction beyond the level-2 exclusion (CVaR +3.0 pt vs R1 on Test A) is **untested**. |

**Bottom line:** for the fixed-size crash (E2), the improvement is clearly worth the small training cost, provided Test B confirms it. For E1 the model is a better-calibrated drop-in with little practical gain.

### Perspectives

1. **TODO: pre-register a Test B overlay comparison** before any Test B data exists (the §9.5 survival comparisons are already fixed). The comparison: R3 with the XGBoost E2 exclusion vs R3 with the level-2 E2 exclusion vs R1, under the §8.1 rules. It tests whether better forecasts buy more tail-risk reduction. Status: **open**, not pre-registered yet. Only valid while Test B is unseen, so it must be committed before the forward data is downloaded.
2. **Level drift.** Pre-register a level-update rule for future periods. For example, refit only the intercept, or a logistic recalibration, on the most recent 12 months before each test window. Report it next to the frozen development fits, never instead of them.
3. **Refit policy.** All fits stop at 2022. A rolling refit (development + validation) is a natural sensitivity for Test B, labelled as such; the frozen fits stay the confirmatory ones (§7.4).
4. **Glass-box alternative.** Since depth-3 trees win, an **explainable boosting machine** (a GA2M: additive shape functions plus a few pairwise interactions) may capture most of the gain while giving plots in place of SHAP. If it matches XGBoost, it would restore the interpretability that level 2 offered.
5. **Features.** SHAP points to distance to the 200-day average, Bollinger width and recent extreme moves beyond volatility. The planned SEC EDGAR extension (dilution, delisting notices, cash runway; `PROJECT.md` §10) is the obvious next source of signal for E2.
6. **Phase 7.** The random survival forest (ExtraSurvivalTrees probe pending) would show whether a log-rank forest on a subsample matches boosting on all the data. Given the cost difference, boosting is the stronger candidate for this question.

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
| `src/penny_xgb/run.py` | `probe` → `tune` → `develop` → `validate` → `export-test-a` → `test-a` (each once); `load_models()` to reuse saved models |
| `tests/test_model.py` | Synthetic tests (CPU) |
| `notebooks/xgb_colab.ipynb` | Colab GPU notebook driving the steps (draft, not executed) |

## Setup

**Local (tests on CPU):**

```bash
cd xgb
uv sync
uv run pytest
```

**Colab (GPU runtime, T4 or better): use the notebook `xgb/notebooks/xgb_colab.ipynb`.** It clones the repository at a pinned commit, installs the locked versions, runs each step through `penny_xgb.run` with step switches, keeps the results and the trial log on Drive (so the run-once guards survive a runtime reset), saves the models and checks that they reload. The same steps from a shell, without the notebook:

```bash
cd /content
git clone https://github.com/Sathapana/PennyStock_survival.git
cd PennyStock_survival && git checkout <commit>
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

# {(event, model name): fitted model}; load_models(device="cpu") forces the CPU
models = load_models()
# frame: landmarks with the 22 features -> F(k), k = 1..20
F = models[("E2", "X1_xgb_dth")].predict(frame)
```

XGBoost's model file does not keep the device. `load_models()` puts the boosters back on their training device (GPU) when one is present, where predictions equal the saved ones **exactly**. On a CPU the predictions differ only by float summation noise, at most 1.4e-6 observed (`CROSS_DEVICE_TOLERANCE` = 1e-5).
