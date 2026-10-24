# Report — Crash hazard in US penny stocks: does anything beat a volatility forecast?

> Status: **interim final report**, 2026-10-24. All phases are complete except **Test B** (forward data, evaluated on or after 2027-05-31) and Phase 7 (optional, deferred to a Google Colab notebook). The **XGBoost extension** (`APPROACHES.md` §9, `xgb/`) is done through Test A. It is descriptive and kept apart from the pre-registered verdicts (§3.4).
> Specification and pre-registered rules: `PROJECT.md` (frozen at tag `spec-frozen`; protocols §6.1, §7.4, §8.1 were each committed before the run they govern). Design decisions: `PROBLEMATICS.md`. Every model trial: `trials_log.csv` (trials 1–68; 13–16 invalid, kept); for the extension, `xgb/trials_log.csv` (trials 1–14).

---

## 1. Answer in brief

**Question.** For a volatile US small cap ($0.50–$5) on a given day, what is the probability of a crash within the next 20 trading days, and does anything predict it better than a **volatility forecast plugged into a random walk** (baseline B2)?

| Event | What it is | Verdict |
|---|---|---|
| **E1** (primary) | Low falls ≥ 2 σ√20 below the running peak (volatility-scaled crash) | **H0 stands.** No model beats B2 with a calibrated forecast, on validation or on Test A. A volatility-scaled crash is explained by a volatility forecast. |
| **E2** (secondary) | Low falls ≥ 30% below the running peak (fixed-size crash) | **Features add value, replicated once.** The discrete-time hazard on 22 features beats B2 on validation and again on Test A, with calibrated slopes. Forward confirmation (Test B) pending. |

**Risk overlay** (risk reduction only — every rule loses money):
- The pre-registered rule, excluding each day's top decile of predicted E1 risk, does **not** reduce tail risk. This held on validation and on Test A.
- Excluding the top decile of predicted **E2** risk does reduce it. This rule was chosen after validation and confirmed on Test A: CVaR 5% improves by **3.0 pt**, CI [+2.4, +3.7], with a slightly higher mean.
- Inverse-volatility weighting alone gives a reduction of the same size.

Formally, H1 (§1 of `PROJECT.md`) is posed for the primary event and requires validation **and** the forward test. For E1 it is **not supported**: validation already failed the calibration-slope band. For E2 the evidence is positive on two out-of-sample periods, with Test B still to come.

**Beyond the pre-registered models (extension, descriptive).** A gradient-boosted discrete-time hazard (XGBoost, shallow trees, the same 22 features) was added after Test A had been seen. On validation **and** on Test A, it passes the §7.3 rule vs B2 **and** beats the selected level-2 model for **both** events, including E1, where its calibration slope (0.82–0.88) is inside the band. This does not change the verdicts above: the model was chosen after those periods were seen, and only Test B can confirm it. It does suggest that the E1 failure is partly a limit of model form. E1 nonetheless stays nearly unpredictable: the best model improves on the base rate by 3.5–4.3% in Brier skill.

---

## 2. Setup (details in `PROJECT.md`)

- **Data.** A frozen copy of the sibling project's point-in-time universe: 3,307 series, 5.26M daily bars, 2016-01-04 → 2026-10-21. There are 589,609 universe member-days (price $0.50–$5 as traded, liquidity filters). Prices are split-adjusted for returns and events, and as traded for filters (`PROVENANCE.md`).
- **Landmarks.** Every member-day with ≥ 80 prior bars; horizon H = 20 bars. The running peak starts at day t. Events use the bar **low** (P1). A landmark is censored at the series end; delisting is treated as censoring.
- **Splits** (never random, purged, 20-bar embargo):

  | Period | Dates | Landmarks evaluated |
  |---|---|---|
  | Development | 2016–2022 | walk-forward folds 2018–2022 (260,131 test landmarks) |
  | Validation | 2023–2024 | 115,203 |
  | Test A | 2025-02-03 → 2026-09-23 | 102,248 |
  | Test B | from 2026-10-22 (forward) | pending |

- **Models.**
  - B0: Kaplan-Meier.
  - B1: Cox on log σ.
  - **B2:** HAR volatility forecast → Monte-Carlo first passage of a driftless random walk → per-k logistic recalibration (P4).
  - Level 1: B2 with Student-t steps.
  - **Level 2:** Cox PH and a discrete-time hazard (splines for k and 5 features), both on 22 frozen features. The Cox model is σ-tercile stratified because the Schoenfeld test rejected proportional hazards.
  - Level 2 used the same features for both events, with no per-event selection.
  - **Extension (§9, added after Test A had been seen; descriptive):** XGBoost on person-period rows (the 22 features + k). Tuned on development (2021–22 inner split), fitted on development only, as a 3-seed ensemble.
- **Metric and rule (§7.3).** The primary metric is the IPCW Brier score at k = 20. A model adds value if the 95% calendar-month block-bootstrap CI of its paired difference vs B2 lies entirely below 0 **and** its calibration slope lies in [0.8, 1.2].
- **Selection** happened once, on validation: the lowest Brier per event. E1 → stratified Cox; E2 → discrete-time hazard. All models are used **as fitted on development** (no refit) on validation and Test A (owner decision before Test A, §7.4).

---

## 3. Results

### 3.1 Descriptive (Phase 4, development)

Probability of a crash by 20 bars, from Kaplan-Meier:

| | E1 | E2 |
|---|---|---|
| Penny universe | 9.8% [7.7, 12.2] | 21.4% [17.8, 25.1] |
| Mid-cap reference | 11.3% [8.8, 14.3] | 3.4% [2.0, 5.2] |

- A volatility-scaled crash (E1) is **not** a penny phenomenon: it is as frequent in mid-caps. A fixed 30% crash (E2) is.
- E1 falls steeply with trailing σ in both sets: penny σ quintile 1 → 5 goes from 15.8% to 2.4%. This is volatility mean reversion: a high trailing σ overstates the coming σ, which a forecast (B2) corrects.

Figures: `results/km/km_penny_vs_midcap.png`, `km_by_sigma_quintile.png`, `km_by_year.png`.

### 3.2 Survival models

IPCW Brier at k = 20, with the difference vs B2 (recalibrated), its 95% month-block CI, and the calibration slope:

**E1 (primary)**

| Model | Development walk-forward | Validation 2023–24 | Test A 2025–26 |
|---|---|---|---|
| B2 recalibrated (the bar) | 0.09023 · slope 0.99 | 0.07578 · slope 0.56 | 0.06098 · slope 0.42 |
| B1 Cox on log σ | +0.00040 [−0.00031, +0.00122] | −0.00015 [−0.00071, +0.00050] | −0.00000 [−0.00073, +0.00080] |
| Level 1 Student-t, recal. | −0.00069 [−0.00108, −0.00025] · 1.42 | −0.00045 [−0.00073, −0.00018] · 0.87 | −0.00055 [−0.00097, −0.00007] · 0.79 |
| **Stratified Cox (selected)** | −0.00072 [−0.00156, +0.00018] · 0.89 | −0.00089 [−0.00164, −0.00014] · **0.75** | −0.00065 [−0.00127, **+0.00005**] · **0.64** |
| Discrete-time hazard | −0.00045 [−0.00168, +0.00080] · 0.92 | −0.00072 [−0.00147, −0.00001] · 0.84 | −0.00072 [−0.00138, +0.00009] · 0.95 |
| **§7.3 decision** | (not decided here) | **no** (slope) | **no** (CI and slope) |
| *XGBoost (extension, descriptive)* | *−0.00094 [−0.00170, −0.00022] · 0.91* | *−0.00164 [−0.00258, −0.00083] · 0.88* | *−0.00117 [−0.00163, −0.00065] · 0.82* |

- Uno's C at τ = 20 was 0.672 for B2 on development. On Test A it was B2 0.638, Cox 0.655, discrete-time hazard 0.660, XGBoost 0.682.
- Observed E1 rate: 8.3% on validation, 6.6% on Test A.

**E2 (secondary)**

| Model | Development walk-forward | Validation 2023–24 | Test A 2025–26 |
|---|---|---|---|
| B2 recalibrated (the bar) | 0.17531 · slope 1.10 | 0.18610 · slope 1.12 | 0.21480 · slope 1.27 |
| B2 raw (no recalibration) | −0.00409 [−0.00938, +0.00063] | +0.00027 [−0.00270, +0.00286] | −0.00512 [−0.01081, +0.00064] |
| Stratified Cox | +0.00118 [−0.00054, +0.00310] · 0.77 | −0.00318 [−0.00456, −0.00187] · 1.04 | −0.00579 [−0.00846, −0.00342] · 1.14 |
| **Discrete-time hazard (selected)** | −0.00002 [−0.00169, +0.00191] · 0.75 | **−0.00389 [−0.00548, −0.00252] · 0.97** | **−0.00645 [−0.01011, −0.00292] · 1.09** |
| **§7.3 decision** | (not decided here) | **yes** | **yes** |
| *XGBoost (extension, descriptive)* | *−0.00594 [−0.00922, −0.00285] · 0.69* | *−0.00848 [−0.01061, −0.00657] · 0.98* | *−0.01325 [−0.01707, −0.00923] · 0.94* |

- Uno's C on Test A: B2 0.662, discrete-time hazard 0.671, XGBoost 0.689.
- Observed E2 rate: 27.7% on validation, **36.8% on Test A**. Every model under-predicts the level on Test A: about 30–32% predicted, and 33% for XGBoost.

Figures: `results/baselines/reliability_E*.png` (development), `results/test_a/survival_reliability_E*.png`.

**What the features carry.** Relative volume (`log_rvol`, hazard ratio ≈ 1.2 per SD) is the strongest term in every level-2 fit. For E1, σ keeps its inverse sign: Cox coefficient −1.04 within σ terciles. Coefficients: `results/models/validation_coefficients.csv`.

### 3.3 Risk overlay (Phase 8 validation, Phase 9 Test A)

**Book.** One hypothetical trade per landmark: buy at the t+1 open, sell at the close of bar t+20, 3% round-trip cost. Weights are set per day.

**Rules.**
- R0: equal weight.
- R1: inverse volatility (B2's σ̂).
- R2: exclude the day's top decile of predicted risk.
- R3: R1 + R2.

**Metrics.** CVaR 5% (the mean of the worst 5% of trades), with paired month-block CIs. Max drawdown is that of a 20-sleeve daily book.

| Comparison (vs R1) | Validation: Δ CVaR 5% | Validation: Δ mean | Test A: Δ CVaR 5% | Test A: Δ mean | Decision |
|---|---|---|---|---|---|
| **R3, exclusion by E1 Cox — primary** | −0.08 pt [−0.56, +0.51] | −0.07 pt | −0.06 pt [−0.51, +0.36] | +0.02 pt | **does not work** (both periods) |
| R3, exclusion by B2's P(E1) | −0.27 pt [−0.61, +0.09] | −0.04 pt | −0.20 pt [−0.53, +0.17] | +0.08 pt | descriptive |
| **R3, exclusion by E2 discrete-time hazard — secondary, chosen after validation** | +2.70 pt [+2.19, +3.30] | +0.33 pt [+0.11, +0.51] | **+3.01 pt [+2.40, +3.75]** | **+0.42 pt [+0.15, +0.66]** | **works on Test A** |

Further results for the E2 exclusion on Test A:
- The share of trades losing ≥ 30% falls by 1.44 pt [−1.61, −1.29].
- The max drawdown falls by 1.2 pt [−4.2, −0.1].

**Levels on Test A (3% cost):**

| Rule | Mean net return per trade | CVaR 5% | Max drawdown |
|---|---|---|---|
| R0 | −4.6% | −64.1% | 67% |
| R1 | −3.9% | −60.9% | 63% |
| R3 (E2 exclusion) | −3.5% | −57.9% | 62% |

Inverse-volatility weighting alone (R1 vs R0) improves CVaR by 2.6 pt (validation) and 3.1 pt (Test A). **No rule makes money.** This is consistent with the sibling project's conclusion that no entry rule in this universe beats costs. The overlay is a risk-reduction result only.

Figures: `results/overlay/overlay_book.png` (validation), `results/test_a/overlay_book.png`.

### 3.4 Extension: gradient-boosted discrete-time hazard (descriptive; `xgb/README.md`)

- **Protocol:** `APPROACHES.md` §9, pre-registered before any fit (`3527d7b`), but **after** Phase 6, Phase 8 and Test A had been seen. Validation and Test A are therefore descriptive for this model, and **Test B is its confirmatory test**.
- **Tuning:** depth-3 trees win for both events (E1: 190 rounds; E2: 770 rounds). Deeper trees did worse, so the gain comes from **low-order interactions and non-linearities**.
- **Runs:** probe to validate on a Colab Tesla T4 (`b53ac63`). Test A was scored with the saved validate-step models (`9b07a32`). B2 and level 2 reproduce this project's numbers exactly (≤ 1.1e-13).

**Against the selected level-2 model** (95% month-block CIs):

| | Δ Brier vs level 2 | Uno's C: XGBoost / level 2 | Slope: XGBoost / level 2 |
|---|---|---|---|
| E1 validation | −0.00076 [−0.00112, −0.00038] | 0.671 / 0.648 | 0.88 / 0.75 |
| E1 Test A | −0.00051 [−0.00096, −0.00013] | 0.682 / 0.655 | 0.82 / 0.64 |
| E2 validation | −0.00459 [−0.00627, −0.00308] | 0.679 / 0.663 | 0.98 / 0.97 |
| E2 Test A | −0.00679 [−0.00905, −0.00471] | 0.689 / 0.671 | 0.94 / 1.09 |

**Where the skill comes from.** The table splits the Brier improvement over the constant Kaplan-Meier forecast (B0) into layers: B2 (volatility) → selected level 2 → XGBoost.

| | Brier skill of XGBoost vs B0 | B2 | Level 2 | XGBoost |
|---|---|---|---|---|
| E1 validation / Test A | 3.5% / 4.3% | 39% / 56% | 32% / 24% | 28% / 19% |
| E2 validation / Test A | 13.3% / 21.4% | 69% / 76% | 14% / 12% | 17% / 12% |

**What drives it** (SHAP, descriptive):
- E1: σ, the bar k, distance to the 200-day average, the 10/60-day volatility ratio, the market regime.
- E2: k, σ, distance to the 200-day average, Bollinger width, recent extreme moves, breakouts.

**Cost.** Training is negligible: about 2.5 minutes of GPU for all tuning, and under a minute on a CPU to score Test A. The models are saved and reload-checked (`xgb/models/`, git-ignored). The overlay was not run with this model; whether its sharper E2 ranking improves the tail-risk reduction is an open, to-be-pre-registered Test B question.

---

## 4. Interpretation

1. **A volatility-scaled crash is a volatility question.** Once the threshold is scaled by σ, what remains is mostly how well the coming σ is forecast. The HAR forecast in B2 does that, and 22 technical features add at most about 1% of the Brier score. That gain never comes with a calibrated slope. Its high-risk names are calm stocks, so excluding them protects nothing.
2. **A fixed 30% crash carries information beyond volatility.** For E2, relative volume, recent jumps, price level and range features improve the forecast by about 2–3% of the Brier score. The gain held on validation and on Test A, and it translates into a tail-risk reduction in the overlay.
3. **Calibration drifts between regimes.** The event rates move a lot: E2 went 24% (development) → 28% (validation) → 37% (Test A). Every fitted model, the baselines included, misses the level. Slopes stay usable while intercepts do not. A model fitted on 2016–22 and never refitted under-predicts later regimes. That is the price of the strict no-refit protocol, which was chosen deliberately before Test A. The extension narrows the gap without closing it.
4. **Model form matters at the margin (extension, descriptive).** Shallow boosted trees on the same 22 features do better than both level-2 forms on both events and both periods:
   - **E2:** they double the features' contribution over B2.
   - **E1:** they reach a calibrated slope, the condition the stratified Cox missed.

   Point 1 therefore needs a nuance. The E1 shortfall of level 2 is partly a limit of the additive / proportional-hazards forms, not only an absence of signal. The practical reading is unchanged, because E1's total predictability is very small.

---

## 5. Caveats and threats to validity

- **Test A is not clean.** The sibling project used the same period (with a different target). A feasibility probe also computed yearly event rates and a σ-only C-index over all years before the freeze. Test B is the clean test.
- **The E2 bar.** Recalibrated B2 is the pre-registered bar (P4). That choice was made by the owner after seeing the P4 result (a rule gap, flagged). For E2, *raw* B2 has a lower Brier than recalibrated B2 on Test A (−0.0051, CI includes 0). Against raw B2, the discrete-time hazard's Test A gain is only about −0.0013 (point estimate; not a pre-registered comparison). On validation it is about −0.0042. The E2 result is therefore strongest against the pre-registered bar and weaker against the raw forecast.
- **The secondary overlay comparison was chosen after validation.** It was labelled as such and written down before Test A (§7.4). Its Test A confirmation is a genuine out-of-sample check, but a single one.
- **Multiplicity.** There are two events, 8 survival models and 8 overlay rule variants per period. Decisions rest only on the pre-registered comparisons; everything else is descriptive.
- **The extension was added after the results were seen.** XGBoost was pre-registered (§9) after Phase 6, Phase 8 and Test A were known. That adds a model, and two comparisons per event, chosen with hindsight. Its validation and Test A results are descriptive and support no claim until Test B. Minor technical points:
  - the GPU and the CPU give predictions differing by ≤ 1.4e-6;
  - Colab ran Python 3.13 and the local machine 3.12.

  Neither affects the results.
- **Power.** Measured from the monthly spread of the paired differences (level 2 vs B2), a 6-month Test B gives a standard error of the Brier difference of about **0.0007 for E1** and **0.0015–0.0036 for E2**. The E1 gains (≈ 0.0007–0.0009) are about one standard error: Test B cannot resolve them. The E2 gains (≈ 0.004–0.006) are about 2–4 standard errors: Test B can plausibly confirm them, but not with certainty.
- **Process incidents, kept in the record:**
  - A row-order bug in stratified Cox predictions invalidated trials 13–16. It was found on development and fixed before validation.
  - Phase 7 was stopped during a timing check, before any outcome was seen.
- **Universe and data** come from the sibling project unchanged: survivorship handled point in time, series cut at gaps, SIP feed. Delistings are censored, not counted as crashes.

---

## 6. Pending and perspectives

- **Test B (forward, the clean test).** Landmarks from 2026-10-22 to 2027-04-30 on new SIP data, downloaded and cleaned with the ported pipeline into its own folder. Evaluated **once on or after 2027-05-31**, with the same fitted models and rules (`PROJECT.md` §7.4). `python -m penny_hazard.holdout test-b` currently refuses to run until the forward-data step is implemented.
- **Phase 7** (random survival forest, DeepSurv, WTTE-RNN). Protocol `APPROACHES.md` and code are committed. It is deferred to a Google Colab notebook (branch `phase7-rsf-notebook`) because the random survival forest is too slow. A first Colab probe on 2 CPU cores put one protocol fit at 0.8–4.3 h, so an ExtraSurvivalTrees timing probe is prepared but not yet run. Phase 7 is comparison-only and cannot change the H1 selection.
- **XGBoost extension at Test B** (`xgb/`, §3.4). Test B is its confirmatory test, with the same saved models and §9.5 comparisons. **TODO before any Test B data is downloaded:** pre-register its overlay comparison, R3 with the XGBoost E2 exclusion vs R3 with the level-2 E2 exclusion vs R1. The other perspectives from `xgb/README.md`:
  - a pre-registered level-update rule for drift;
  - a rolling refit as a sensitivity check;
  - an explainable boosting machine as a glass-box alternative.
- **Extension:** point-in-time fundamentals and filing events from SEC EDGAR (`PROJECT.md` §10), under a separate pre-registration.

---

## 7. Reproducibility

| Step | Command | Commit |
|---|---|---|
| Baselines, development | `uv run python -m penny_hazard.walkforward` | `d94e652` |
| PH check / level 2 develop / validate | `uv run python -m penny_hazard.models {ph-check, develop, validate}` | `28b0031` / `34fd9f8` / `34fd9f8` |
| Overlay, validation | `uv run python -m penny_hazard.overlay` | `d99843c` |
| Test A (survival + overlay) | `uv run python -m penny_hazard.holdout test-a` | `ccc55ec` |
| Extension: probe, tune, develop, validate (Colab T4) | `xgb/notebooks/xgb_colab.ipynb`, or `uv run python -m penny_xgb.run <step> --device cuda` in `xgb/` | `b53ac63` |
| Extension: Test A (local CPU, saved models) | `uv run python -m penny_xgb.run export-test-a`, then `test-a --device cpu`, in `xgb/` | `255b76b` / `9b07a32` |

Each run requires a clean git tree and appends to its trial log with its commit hash: `trials_log.csv` for the main project, `xgb/trials_log.csv` for the extension.
- **Outputs:** `results/` and `xgb/results/` (committed).
- **Derived data:** `data/derived/` (git-ignored, rebuilt from the copied snapshot by the commands in `CLAUDE.md`).
- **Extension models:** `xgb/models/` (git-ignored; manifest in `xgb/results/models_manifest.json`).
- **Tests:** `uv run pytest` runs 170 tests, and 10 more in `xgb/`.
