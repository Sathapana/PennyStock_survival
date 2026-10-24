# Report — Crash hazard in US penny stocks: does anything beat a volatility forecast?

> Status: **interim final report**, 2026-10-24. All phases are complete except **Test B** (forward data, evaluated on or after 2027-05-31) and Phase 7 (optional, deferred to a Google Colab notebook).
> Specification and pre-registered rules: `PROJECT.md` (frozen at tag `spec-frozen`; protocols §6.1, §7.4, §8.1 were each committed before the run they govern). Design decisions: `PROBLEMATICS.md`. Every model trial: `trials_log.csv` (trials 1–68; 13–16 invalid, kept).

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

- Uno's C at τ = 20 was 0.672 for B2 on development. On Test A it was B2 0.638, Cox 0.655, discrete-time hazard 0.660.
- Observed E1 rate: 8.3% on validation, 6.6% on Test A.

**E2 (secondary)**

| Model | Development walk-forward | Validation 2023–24 | Test A 2025–26 |
|---|---|---|---|
| B2 recalibrated (the bar) | 0.17531 · slope 1.10 | 0.18610 · slope 1.12 | 0.21480 · slope 1.27 |
| B2 raw (no recalibration) | −0.00409 [−0.00938, +0.00063] | +0.00027 [−0.00270, +0.00286] | −0.00512 [−0.01081, +0.00064] |
| Stratified Cox | +0.00118 [−0.00054, +0.00310] · 0.77 | −0.00318 [−0.00456, −0.00187] · 1.04 | −0.00579 [−0.00846, −0.00342] · 1.14 |
| **Discrete-time hazard (selected)** | −0.00002 [−0.00169, +0.00191] · 0.75 | **−0.00389 [−0.00548, −0.00252] · 0.97** | **−0.00645 [−0.01011, −0.00292] · 1.09** |
| **§7.3 decision** | (not decided here) | **yes** | **yes** |

- Uno's C on Test A: B2 0.662, discrete-time hazard 0.671.
- Observed E2 rate: 27.7% on validation, **36.8% on Test A**. Every model under-predicts the level on Test A (≈ 30–32% predicted).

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

---

## 4. Interpretation

1. **A volatility-scaled crash is a volatility question.** Once the threshold is scaled by σ, what remains is mostly how well the coming σ is forecast. The HAR forecast in B2 does that, and 22 technical features add at most about 1% of the Brier score. That gain never comes with a calibrated slope. Its high-risk names are calm stocks, so excluding them protects nothing.
2. **A fixed 30% crash carries information beyond volatility.** For E2, relative volume, recent jumps, price level and range features improve the forecast by about 2–3% of the Brier score. The gain held on validation and on Test A, and it translates into a tail-risk reduction in the overlay.
3. **Calibration drifts between regimes.** The event rates move a lot: E2 went 24% (development) → 28% (validation) → 37% (Test A). Every fitted model, the baselines included, misses the level. Slopes stay usable while intercepts do not. A model fitted on 2016–22 and never refitted under-predicts later regimes. That is the price of the strict no-refit protocol, which was chosen deliberately before Test A.

---

## 5. Caveats and threats to validity

- **Test A is not clean.** The sibling project used the same period (with a different target). A feasibility probe also computed yearly event rates and a σ-only C-index over all years before the freeze. Test B is the clean test.
- **The E2 bar.** Recalibrated B2 is the pre-registered bar (P4). That choice was made by the owner after seeing the P4 result (a rule gap, flagged). For E2, *raw* B2 has a lower Brier than recalibrated B2 on Test A (−0.0051, CI includes 0). Against raw B2, the discrete-time hazard's Test A gain is only about −0.0013 (point estimate; not a pre-registered comparison). On validation it is about −0.0042. The E2 result is therefore strongest against the pre-registered bar and weaker against the raw forecast.
- **The secondary overlay comparison was chosen after validation.** It was labelled as such and written down before Test A (§7.4). Its Test A confirmation is a genuine out-of-sample check, but a single one.
- **Multiplicity.** There are two events, 8 survival models and 8 overlay rule variants per period. Decisions rest only on the pre-registered comparisons; everything else is descriptive.
- **Power.** Measured from the monthly spread of the paired differences (level 2 vs B2), a 6-month Test B gives a standard error of the Brier difference of about **0.0007 for E1** and **0.0015–0.0036 for E2**. The E1 gains (≈ 0.0007–0.0009) are about one standard error: Test B cannot resolve them. The E2 gains (≈ 0.004–0.006) are about 2–4 standard errors: Test B can plausibly confirm them, but not with certainty.
- **Process incidents, kept in the record:**
  - A row-order bug in stratified Cox predictions invalidated trials 13–16. It was found on development and fixed before validation.
  - Phase 7 was stopped during a timing check, before any outcome was seen.
- **Universe and data** come from the sibling project unchanged: survivorship handled point in time, series cut at gaps, SIP feed. Delistings are censored, not counted as crashes.

---

## 6. Pending and perspectives

- **Test B (forward, the clean test).** Landmarks from 2026-10-22 to 2027-04-30 on new SIP data, downloaded and cleaned with the ported pipeline into its own folder. Evaluated **once on or after 2027-05-31**, with the same fitted models and rules (`PROJECT.md` §7.4). `python -m penny_hazard.holdout test-b` currently refuses to run until the forward-data step is implemented.
- **Phase 7** (random survival forest, DeepSurv, WTTE-RNN). Protocol `APPROACHES.md` and code are committed. It is deferred to a Google Colab notebook because the random survival forest is too slow locally. It is comparison-only and cannot change the H1 selection.
- **Extension, done through Test A: GPU discrete-time XGBoost** (`APPROACHES.md` §9, `xgb/README.md`). Added after Test A had been seen, so its results are **descriptive** until Test B.
  - On validation and on Test A, shallow boosted trees on the same 22 features pass §7.3 vs B2 **and** beat the selected level-2 model for both events. For E1, the slope is 0.82–0.88, inside the band the stratified Cox missed.
  - This suggests the E1 result above is partly a limit of model form. E1 nonetheless stays nearly unpredictable: Brier skill vs the base rate is 3.5–4.3%.
  - Its Test B overlay comparison is an open TODO, to be pre-registered before the forward data is downloaded.
- **Extension:** point-in-time fundamentals and filing events from SEC EDGAR (`PROJECT.md` §10), under a separate pre-registration.

---

## 7. Reproducibility

| Step | Command | Commit |
|---|---|---|
| Baselines, development | `uv run python -m penny_hazard.walkforward` | `d94e652` |
| PH check / level 2 develop / validate | `uv run python -m penny_hazard.models {ph-check, develop, validate}` | `28b0031` / `34fd9f8` / `34fd9f8` |
| Overlay, validation | `uv run python -m penny_hazard.overlay` | `d99843c` |
| Test A (survival + overlay) | `uv run python -m penny_hazard.holdout test-a` | `ccc55ec` |

Each run requires a clean git tree and appends to `trials_log.csv` with its commit hash. Outputs are in `results/` (committed); derived data is in `data/derived/` (git-ignored, rebuilt from the copied snapshot by the commands in `CLAUDE.md`). `uv run pytest` runs 170 tests.
