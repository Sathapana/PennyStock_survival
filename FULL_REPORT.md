# When do penny stocks crash? A pre-registered survival study against a volatility baseline

> **Full report** · 2026-10-24 · repository `PennyStock_survival` (branch `main`)
> **Status:** all phases are done up to Test A. **Test B** (forward data, evaluated once on or after 2027-05-31) is still to come, so the conclusions are final for development, validation and Test A, and provisional overall.
> **Companion documents:**
> - `REPORT.md`: the short results summary.
> - `PROJECT.md`: the frozen specification.
> - `PROBLEMATICS.md`: the design experiments.
> - `APPROACHES.md`: the protocols for Phase 7 and the extension.
> - `xgb/README.md`: the XGBoost extension.
>
> **Figures:** the new figures were built from committed result tables by `uv run python -m penny_hazard.report_figures` (`results/report/`); the others come from the phase runs.

---

## Contents

1. [Executive summary](#executive-summary)
2. [Introduction: objective and research question](#1-introduction-objective-and-research-question)
3. [Data and universe](#2-data-and-universe)
4. [The target: landmarks, crash events, censoring](#3-the-target-landmarks-crash-events-censoring)
5. [Design problems settled by experiment (P1–P7)](#4-design-problems-settled-by-experiment-p1p7)
6. [Methodology](#5-methodology)
7. [Results](#6-results)
8. [Discussion](#7-discussion)
9. [Threats to validity](#8-threats-to-validity)
10. [Conclusion and perspectives](#9-conclusion-and-perspectives)
11. [Appendices: glossary, reproducibility, file index](#appendices)

---

## Executive summary

**Question.** For a volatile US small cap ($0.50–$5) on a given day, what is the probability of a **crash within the next 20 trading days**? Does anything predict it better than a **volatility forecast plugged into a random walk** (baseline **B2**)?

**Approach.** Each stock-day is a *landmark*. The study follows each landmark for 20 bars and models the time to the first crash with survival methods, censoring at the end of the series. Two crash definitions:
- **E1 (primary):** the low falls 2·σ·√20 below the running peak (a crash scaled by volatility);
- **E2 (secondary):** the low falls 30% below the running peak.

Models climb a ladder: Kaplan-Meier → volatility-only baselines → interpretable models on 22 features (Cox, discrete-time hazard). Every design choice, model and decision rule was fixed and committed **before** the data that judges it was looked at. Validation (2023–24) and Test A (2025–26) were each run once.

**Findings.**

| | E1, volatility-scaled crash (primary) | E2, 30% crash (secondary) |
|---|---|---|
| Pre-registered verdict | **H0 stands.** No interpretable model beats B2 with a calibrated forecast (validation and Test A). | **Features add value.** The discrete-time hazard beats B2 on validation and again on Test A, with calibrated slopes. |
| How much is predictable at all | Very little: the best model gains only 3.5–4.3% Brier skill over the base rate. | Substantial: 13–21% skill, about three-quarters of it from the volatility forecast. |
| Extension (XGBoost, descriptive) | Beats B2 **and** level 2 with a calibrated slope on validation and Test A. E1's failure is partly a limit of model form. | Beats level 2 by another 2.5–3.3% of the Brier score on both periods. |
| Risk overlay | Excluding the top decile of predicted E1 risk does **not** reduce tail losses. | Excluding the top decile of predicted E2 risk cuts the worst-5% loss by about 3 points (validation and Test A). |

All model books lose money after costs, which confirms the sibling project's finding. The overlay is a **risk-reduction** result, not a trading strategy.

![Brier difference vs B2 for every model, event and period](results/report/fig_brier_vs_b2.png)

*Figure 1. Each model's IPCW Brier score at 20 bars minus B2's, with 95% calendar-month block-bootstrap CIs. Left of the dashed line means better than the volatility baseline. The pre-registered decisions are on validation and Test A; the XGBoost extension is descriptive.*

---

## 1. Introduction: objective and research question

### 1.1 Background

This project is a **separate successor** to `PenyStock_prediction` (the "sibling"). The sibling searched for entry rules in the same universe and found that **no entry rule beats trading costs**: the *direction* of price moves in these stocks is close to unpredictable.

Volatility is different. It clusters and can be forecast, so *the risk of a large drop* may be learnable even when the direction is not. That motivates the pivot from "when to buy" to "**when does a crash happen**". The main danger of the pivot is building a model that looks good only because it **re-encodes volatility**. Every model here is therefore compared with a strong volatility-only baseline.

### 1.2 Objective and hypotheses

**Objective.** At each landmark t, using only information available at the close of t, estimate the survival function

  S(k | x_t) = P(no crash within k trading days), k = 1…20,

and assess whether features beyond volatility improve it.

| Hypothesis | Statement (pre-registered, `PROJECT.md` §1) |
|---|---|
| **H1** | The best interpretable model improves the IPCW Brier score at k = 20 over the **recalibrated volatility-forecast random walk B2**, with a 95% block-bootstrap CI excluding 0, on validation **and** on the forward test. |
| **H0** (equally valid) | Crash timing in this universe is explained by a good volatility forecast; technical features add nothing measurable. |

### 1.3 Why survival analysis

- **Timing matters, not just occurrence.** A crash on day 2 differs from one on day 19 for anyone holding a position. Survival models give the whole curve, P(crash by k) for every k.
- **Censoring is real.** Series end (delistings, data cuts), so some landmarks are not followed for 20 bars. Survival methods and **IPCW** (inverse probability of censoring weighting) use those landmarks correctly instead of dropping them.
- **Landmarking avoids look-ahead.** Each landmark uses only features at t, so features are fixed covariates, with no time-varying machinery that could leak the future.

### 1.4 Non-goals

- No entry signals and no profitability claim. The sibling settled that; the overlay is judged on risk only.
- **Delisting is not a target event.** Delistings mix failures with acquisitions, and the asset list has no reason codes, so they are treated as censoring.
- No fundamentals in the main study. SEC EDGAR data is a later, separately pre-registered extension.
- Deep learning is a comparison point only (Phase 7, deferred).

### 1.5 Research discipline

The study is built to make **hindsight bias** hard:

```text
 PROBLEMATICS.md            config/frozen.yaml          protocols §6.1 §7.4 §8.1 §9
 design rules written  -->  spec frozen (tag     -->    written & committed BEFORE
 before each experiment     `spec-frozen`)              the run they govern
          |                                                     |
          v                                                     v
 design_log.csv  (P1-P7)                     trials_log.csv  (every model x event x period)
 development outcomes only                   validation, Test A: run ONCE each
```

- **Clean runs.** Every outcome run requires a clean git tree, and its commit hash is logged.
- **Nothing is hidden.** Invalid runs stay in the log, flagged (trials 13–16, a row-order bug found on development).
- **Gaps are flagged.** When a rule left a gap (P4), the owner's decision is flagged as made after seeing the result.

---

## 2. Data and universe

### 2.1 Snapshot

The data is a **frozen copy** of the sibling's processed data. Each file has a SHA-256 checksum and row count (`PROVENANCE.md`), and the copy is verified before every phase that reads it.

| Item | Value |
|---|---|
| Daily panel | 5,264,241 bars, 3,307 series, 2016-01-04 → 2026-10-21, SIP feed (Alpaca) |
| Prices | Split-adjusted OHLC for returns, events and indicators; as-traded close and dollar volume for filters only |
| Universe | 589,609 point-in-time member-days: as-traded price $0.50–$5, plus the sibling's liquidity filters (`config/pipeline.yaml`) |
| Unit | **Series**, not symbol: tickers are reused, and series are cut at gaps > 30 days and at discontinuities. Nothing rolls across a cut |
| Market context | IWM daily bars (market-regime feature) |
| Mid-cap reference | 3,482 exchange-listed symbols downloaded separately (SIP), cleaned with the ported pipeline; used for descriptive comparison only (P6) |

### 2.2 Time-ordered splits

![Time-ordered splits](results/report/fig_timeline.png)

*Figure 2. Development, validation and Test A are fixed periods. Test B is forward data collected after the copy. Landmarks whose 20-bar window crosses a period boundary are purged, and a 20-bar embargo follows each boundary.*

| Period | Use | Landmarks evaluated |
|---|---|---|
| Development 2016–2022 | Design experiments, model development; expanding walk-forward folds 2018–2022 | 341,776 (260,131 in walk-forward test folds) |
| Validation 2023–2024 | **Model selection** and the decision rule, **once** | 115,203 |
| Test A 2025-02-03 → 2026-09-23 | Once. Secondary: the sibling had already used this period | 102,248 |
| Test B 2026-10-22 → 2027-04-30 | Once, on or after 2027-05-31. **The clean test** | pending |

---

## 3. The target: landmarks, crash events, censoring

### 3.1 Landmarks

A landmark is every universe member-day with at least **80 prior bars**, which is the warm-up needed by the longest indicators (584,106 of 589,609 member-days qualify). Each landmark is followed for **H = 20 bars**.

### 3.2 Crash events

The running peak **starts at t**, never before it. A crash is the first bar k whose **low** falls far enough below it:

```text
peak(k) = max(close_t, close_t+1, ..., close_t+k-1)        (running peak, from t)
drawdown(k) = log(low_t+k / peak(k))

E1 (primary)   : drawdown(k) <= -2.0 * sigma_t * sqrt(20)   volatility-scaled (kappa = 2)
E2 (secondary) : low_t+k <= 0.70 * peak(k)                  fixed 30% drop
E2b, E3        : 50% drop; liquidity death (5-bar dollar volume < $50k) - sensitivity only
```

σ_t is the 60-day volatility at t, computed only from data up to and including t.

- **E1 asks:** "Did the stock fall much more than its own volatility predicts?"
- **E2 asks:** "Did the stock lose 30%?" That is closer to an investor's loss, but partly mechanical: volatile stocks reach 30% more easily.

### 3.3 Censoring

A landmark without a crash is censored at min(H, bars left in the series). Survivors followed for all 20 bars count as survivors at 20, not as censored. The IPCW weights come from a Kaplan-Meier estimate of the censoring distribution on the training set.

---

## 4. Design problems settled by experiment (P1–P7)

Seven design questions were open after the draft specification. Each was settled by an experiment whose **decision rule was written before it ran**. Each used **development data only** and was logged in `design_log.csv`. No model with the 22 features was fitted. These experiments chose the *question*, not the *answer*.

| Id | Question | Rule (written first) | Result | Decision |
|---|---|---|---|---|
| **P1** | Detect crashes on closes or on lows? | Lows, unless bad-print spikes are ≥ 20% of the low-only events | Spikes are 1.5% of 16,658 low-only events | **Low-based** |
| **P2** | Horizon H = 20 or 10 bars? | H = 20 unless Test B would get < 1,000 events | 3,058 (E1) and 6,683 (E2) projected Test B events | **H = 20** |
| **P3** | Primary event: E1 or E2? | The event that σ alone ranks *less* well | σ-only Uno's C: E1 0.350, E2 0.674 | **E1 primary, κ = 2** |
| **P4** | Which volatility forecast inside B2? | Lowest Brier, and slope in [0.8, 1.2] | HAR has the lowest Brier, but no option passes the slope band | **HAR + logistic recalibration** (owner decision on a rule gap, flagged) |
| **P5** | Train on all landmarks or a subsample? | Densest option using < 50% of RAM and < 30 min | All landmarks: lbfgs 23 s / 5.8 GB; IRLS 380 s / 11.2 GB | **All landmarks, lbfgs** |
| **P6** | Mid-cap reference threshold | $20M if ≥ 300 eligible stocks on every day | Minimum 344 at $20M | **$20M**, close ≥ $10 |
| **P7** | Is a 3% round trip realistic? | Keep 3% unless the measured cost differs by more than 2× | Median spread 0.72% + 2 × 0.5% slippage = 1.72% | **3%** (conservative), with 1% and 5% as sensitivity runs |

**P2: event counts** (`results/design/P2_counts.csv`)

| H | Event | Development events (rate) | Validation events (rate) | Projected Test B events | Design effect |
|---|---|---|---|---|---|
| 20 | E1 κ = 2 | 33,446 (9.8%) | 9,819 (8.2%) | 3,058 | 585 |
| 20 | E2 | 73,096 (21.4%) | 33,074 (27.5%) | 6,683 | 763 |

The design effect is in the hundreds: crash rates move month by month with regimes, so a 6-month test carries only a few *effective* months. This finding shaped every later power statement.

**P3: how much does σ alone rank each event?** (`results/design/P3_sigma_concordance.csv`)

| Event | Dev rate | Random-walk mean P (trailing σ) | σ-only Uno's C [95% CI] |
|---|---|---|---|
| E1 κ = 1.5 | 20.0% | 16.4% | 0.369 [0.342, 0.400] |
| **E1 κ = 2.0** | **9.8%** | 5.2% | **0.350 [0.320, 0.384]** |
| E1 κ = 2.5 | 5.3% | 1.3% | 0.332 [0.301, 0.367] |
| E2 (30%) | 21.4% | 23.1% | 0.674 [0.641, 0.701] |

The key discovery is that **E1's C is below 0.5: high-σ stocks have *fewer* volatility-scaled crashes**. This is volatility mean reversion. A high trailing σ overstates the coming σ, so the threshold 2·σ·√20 is too wide for these stocks. A volatility *forecast* is exactly what should correct this, which is why B2 uses one.

**P4: choosing the forecast inside B2** (walk-forward 2018–22, E1)

| Option | Mean IPCW Brier at 20 | Calibration slope | Mean predicted / observed |
|---|---|---|---|
| (a) trailing σ | 0.09574 | undefined | 5.2% / 10.3% |
| (b) EWMA (λ = 0.94) | 0.09537 | 0.08 | 6.2% / 10.3% |
| **(c) pooled HAR** | **0.09158** | 0.14 | 8.6% / 10.3% |
| (d) HAR + liquidity | 0.09159 | 0.14 | 8.4% / 10.3% |

No option produced calibrated probabilities. The random walk's P(E1) moves steeply with σ_t / σ̂, while the observed rate hardly does. The rule had no branch for this outcome. The owner chose **HAR + per-k logistic recalibration**, a volatility-only model with two calibration parameters. That makes B2 a *strong* bar, and the raw B2 is always reported next to it. This decision was taken after seeing the numbers, and it is flagged throughout.

---

## 5. Methodology

### 5.1 Features (22, frozen)

All features are computed per series on full history, **using only data up to the close of t**. This is enforced by a truncation test: deleting all data after t leaves every feature unchanged, checked on synthetic data and on 25 random real series. The 15 ported features reproduce the sibling's table exactly.

| Group | Features |
|---|---|
| Ported from the sibling (15) | `sigma` (60-day), `log_rvol` (relative volume), `clv` (close location), `gap`, `ret_1_z`, `ret_5_z`, `ret_20_z`, `drawdown_20`, `breakout_20`, `breakout_55`, `dist_ma200`, `log_price`, `log_dollar_volume`, `vol_rank_pct`, `market_regime` (IWM vs its 50-day mean) |
| TA-Lib (4) | `adx_14`, `mfi_14`, `bb_width_20_2`, `macd_hist_12_26_9_over_atr_14` |
| Volatility dynamics (3) | `sigma_10_over_60`, `jump_count_60`, `max_abs_ret_z_20` |

### 5.2 The modelling ladder

| Level | Model | Role |
|---|---|---|
| 0 | Kaplan-Meier: penny vs mid-cap, by year, by σ quintile | Descriptive |
| B0 | Kaplan-Meier on the training set (the same curve for every stock) | Floor |
| B1 | Cox on log σ | "Is it just volatility?" |
| **B2** | **HAR volatility forecast → Monte-Carlo first passage of a driftless random walk → per-k logistic recalibration** | **The bar to beat** |
| 1 | B2 with Student-t steps | Fat tails, no features |
| **2** | **Cox PH** (σ-tercile stratified, Efron ties) and **discrete-time hazard** (one row per landmark per day, logistic, splines for k and 5 key features), both on the 22 features | **Interpretable core** |
| 3–4 | Random survival forest, DeepSurv, WTTE-RNN | Comparison only (Phase 7, deferred) |
| Extension | Gradient-boosted discrete-time hazard (XGBoost, GPU), §9 | Descriptive; Test B confirms |

**How B2 works.** A pooled HAR model regresses log realized variance over the next 20 bars on the log realized variance over the past 1, 5 and 22 bars (with a smearing retransform), giving σ̂. A Monte-Carlo table gives the probability that a driftless random walk with daily step σ̂ crosses the crash threshold by bar k. A logistic recalibration, logit P = a_k + b_k · logit p, is refitted on every training set. No feature other than the volatility forecast enters B2.

**The level-2 models.** Preprocessing is fitted on the training set: winsorizing at 1% / 99%, median imputation with missing flags, then standardizing. A Schoenfeld test rejected proportional hazards for both events (13 and 14 of 22 covariates at α = 0.05/22), so by the pre-registered rule the Cox model is **stratified by σ tercile**. The discrete-time hazard models logit h(k | x) = η(x) + γ(k), with cubic splines for k and for 5 features chosen in advance (σ, the σ ratio, 20-day return, drawdown, dollar volume). It is fitted on all 6.8M person-day rows with lbfgs (P5).

### 5.3 Evaluation

| Metric | Role |
|---|---|
| **IPCW Brier score at k = 20** | Primary: the mean squared error of P(crash by 20), corrected for censoring |
| Integrated Brier over k = 1…20 | Secondary |
| Uno's C at τ = 20; cumulative/dynamic AUC at k = 5 and 20 | Ranking |
| Calibration slope and intercept of P(crash by 20) | Required: the overlay uses probabilities |

**Confidence intervals.** All CIs come from a **calendar-month block bootstrap** (1,000 replicates), **paired** across models: the same resampled months are used for every model. Paired differences cancel the common month-to-month swings that dominate crash rates.

**Decision rule (§7.3, fixed before any model).** A model **adds value** if:
1. its Brier at 20 beats B2 with the **95% CI of the difference entirely below 0**, **and**
2. its calibration slope lies in **[0.8, 1.2]**.

**Selection and fitting.**
- **Selection happened once, on validation:** the lowest Brier per event among the level-2 candidates. That gave E1 the stratified Cox and E2 the discrete-time hazard.
- **Every model is used as fitted on development**, on validation and on the tests (owner decision before Test A, §7.4).

### 5.4 The risk overlay (Phase 8, §8.1)

A volatility-adjusted crash probability is only useful if it changes decisions. The overlay tests one use: **dropping the riskiest names**.

| Element | Definition |
|---|---|
| Trades | One hypothetical trade per landmark: buy at the open of t+1, sell at the close of t+20, 3% round-trip cost (1% / 5% as sensitivity) |
| R0 / R1 | Equal weight / inverse volatility (B2's σ̂), weights set within each day |
| R2 / R3 | Drop the day's **top decile** of predicted risk, then R0 / R1 weights |
| Metrics | Mean net return; **CVaR 5%** (mean of the worst 5% of trades); share of trades losing ≥ 30%; max drawdown of a 20-sleeve daily book; paired month-block CIs |
| Decision | **R3 vs R1**: works if CVaR improves with the CI entirely above 0 **and** the mean return is not lower |

- **Primary comparison:** exclusion by the selected **E1** model.
- **Secondary comparison:** exclusion by the **E2** model, added after validation and before Test A, labelled as such.

### 5.5 Run discipline and logs

| Log | Contents |
|---|---|
| `design_log.csv` | P1–P7: setting, result, decision, commit |
| `trials_log.csv` | Every model × event × period × setting (trials 1–68; 13–16 invalid, kept) |
| `xgb/trials_log.csv` | The extension's own trials (1–14) |

Validation and Test A each ran once. The runners refuse to run again once their outputs exist.

---

## 6. Results

### 6.1 Descriptive: how often do crashes happen? (Phase 4, development)

![Kaplan-Meier: penny vs mid-cap](results/km/km_penny_vs_midcap.png)

*Figure 3. Cumulative probability of a crash by bar k, penny universe vs mid-cap reference, with 95% month-block CIs.*

| P(crash by 20 bars) | Penny universe (341,776 landmarks) | Mid-cap reference (2,053,631 landmarks) |
|---|---|---|
| E1 (volatility-scaled) | **9.8%** [7.7, 12.2] | **11.3%** [8.8, 14.3] |
| E2 (30% drop) | **21.4%** [17.8, 25.1] | **3.4%** [2.0, 5.2] |

**A volatility-scaled crash is not a penny-stock phenomenon:** it is as frequent among mid-caps. A 30% crash is: it is six times more frequent in penny stocks.

![Kaplan-Meier by sigma quintile](results/km/km_by_sigma_quintile.png)

*Figure 4. Crash probability by trailing-σ quintile.*

| σ quintile (penny) | 1 (calmest) | 2 | 3 | 4 | 5 (most volatile) |
|---|---|---|---|---|---|
| E1 by 20 bars | 15.8% | 13.2% | 10.7% | 6.9% | **2.4%** |
| E2 by 20 bars | 6.3% | 14.0% | 21.2% | 28.3% | **37.4%** |

The two events move in **opposite directions** with σ:
- **E1 falls** with σ. This is the mean-reversion effect found in P3, and it appears in mid-caps too (17.0% → 6.2%).
- **E2 rises** with σ, as a mechanical threshold would.

![Kaplan-Meier by year](results/km/km_by_year.png)

*Figure 5. Crash probability by landmark year.*

Rates swing strongly between years. The E2 rate rose from 9–10% (2016–17) to 26–35% (2020–22). This regime drift returns as a calibration problem in every later phase.

### 6.2 Volatility-only baselines (Phase 5, development walk-forward 2018–22)

| Model | E1 Brier | Δ vs B2 [95% CI] | E1 slope | E2 Brier | Δ vs B2 [95% CI] | E2 slope |
|---|---|---|---|---|---|---|
| B0 Kaplan-Meier | 0.09236 | +0.00213 [+0.00155, +0.00276] | — | 0.19210 | +0.01678 [+0.01161, +0.02296] | — |
| B1 Cox on log σ | 0.09063 | +0.00040 [−0.00031, +0.00122] | 1.79 | 0.17777 | +0.00246 [+0.00027, +0.00482] | 0.84 |
| B2 raw | 0.09021 | −0.00002 [−0.00293, +0.00260] | 0.14 | 0.17122 | −0.00409 [−0.00938, +0.00063] | 0.47 |
| **B2 recalibrated** | **0.09023** | 0 | **0.99** | **0.17531** | 0 | **1.10** |
| Level 1 (Student-t) | 0.08954 | −0.00069 [−0.00108, −0.00025] | 1.42 | 0.17254 | −0.00277 [−0.00457, −0.00126] | 0.91 |

- **B2 recalibrated is well calibrated in slope** (0.99 for E1), the exit criterion of Phase 5.
- **Fat tails help but over-shrink.** Level 1 (Student-t steps) beats B2 in Brier, but its E1 slope (1.42) shows probabilities that are too flat.
- **Level drift starts here.** Every fold trains on earlier, calmer years and under-predicts the level (E1: 8.7% predicted vs 10.3% observed).

<p float="left">
  <img src="results/baselines/reliability_E1.png" width="49%" alt="Baseline reliability E1"/>
  <img src="results/baselines/reliability_E2.png" width="49%" alt="Baseline reliability E2"/>
</p>

*Figure 6. Reliability of the baselines on the development walk-forward: mean predicted vs IPCW-observed probability, by decile. Raw B2 is badly over-dispersed for E1; recalibration fixes the slope.*

**Power.** The paired Brier difference has a month-block design effect of 60–150. A 6-month Test B can therefore resolve only differences of roughly 0.0007 or more for E1, and 0.0015–0.0036 or more for E2.

### 6.3 Interpretable models: development and the validation decision (Phase 6)

**Development walk-forward (reported, not decided):**

| | Stratified Cox | Discrete-time hazard |
|---|---|---|
| E1 Δ vs B2 | −0.00072 [−0.00156, +0.00018] | −0.00045 [−0.00168, +0.00080] |
| E2 Δ vs B2 | +0.00118 [−0.00054, +0.00310] | −0.00002 [−0.00169, +0.00191] |

On development, no candidate's CI vs B2 excludes 0.

**Validation 2023–24, run once (the decision):**

| Model | E1 Brier | Δ vs B2 [95% CI] | E1 slope | E2 Brier | Δ vs B2 [95% CI] | E2 slope |
|---|---|---|---|---|---|---|
| B0 Kaplan-Meier | 0.07685 | +0.00107 [+0.00062, +0.00154] | — | 0.20479 | +0.01869 [+0.01406, +0.02384] | — |
| B1 Cox on log σ | 0.07564 | −0.00015 [−0.00071, +0.00050] | 1.82 | 0.18756 | +0.00145 [−0.00056, +0.00357] | 1.06 |
| B2 raw | 0.07669 | +0.00090 [+0.00017, +0.00175] | 0.09 | 0.18637 | +0.00027 [−0.00270, +0.00286] | 0.68 |
| **B2 recalibrated** | **0.07578** | 0 | **0.56** | **0.18610** | 0 | **1.12** |
| Level 1 (Student-t) | 0.07533 | −0.00045 [−0.00073, −0.00018] | 0.87 | 0.18549 | −0.00061 [−0.00106, −0.00020] | 0.99 |
| Stratified Cox | **0.07490** ✔ selected | −0.00089 [−0.00164, −0.00014] | **0.75** | 0.18293 | −0.00318 [−0.00456, −0.00187] | 1.04 |
| Discrete-time hazard | 0.07506 | −0.00072 [−0.00147, −0.00001] | 0.84 | **0.18221** ✔ selected | −0.00389 [−0.00548, −0.00252] | 0.97 |

- **E1 does not add value.** The selected stratified Cox beats B2 with its CI below 0, but its slope (0.75) fails the band. The discrete-time hazard would have passed (slope 0.84), but the rule binds to the selected candidate. This was reported, not acted on.
- **E2 adds value.** The discrete-time hazard beats B2 by −0.00389 [−0.00548, −0.00252], with slope 0.97.

![Calibration slopes](results/report/fig_calibration_slopes.png)

*Figure 7. Calibration slopes, by model and period; the shaded area is the rule's [0.8, 1.2] band. For E1, B2 (0.99 → 0.56 → 0.42) and the stratified Cox (0.89 → 0.75 → 0.64) drift out of the band from development to Test A; the discrete-time hazard and XGBoost stay inside it. The E2 slopes stay usable.*

**What the features carry.** The figure shows the hazard ratios of the stratified Cox fitted on all development landmarks.

![Cox hazard ratios](results/report/fig_cox_hazard_ratios.png)

*Figure 8. Hazard ratio per 1 SD of each feature, within σ terciles. Filled markers: the 95% CI excludes 1.*

- **Relative volume** (`log_rvol`) and **Bollinger width** raise the hazard for both events. Relative volume is the strongest term in every level-2 fit.
- **Recent breakouts and extreme moves** lower it for both events.
- **σ goes opposite ways.** It *lowers* E1 risk (HR 0.35 per SD, even within σ terciles) and *raises* E2 risk, the same pattern as the Kaplan-Meier quintiles.

### 6.4 Test A 2025–26 (Phase 9, run once)

| Model | E1 Brier | Δ vs B2 [95% CI] | E1 slope | E2 Brier | Δ vs B2 [95% CI] | E2 slope |
|---|---|---|---|---|---|---|
| B0 Kaplan-Meier | 0.06249 | +0.00151 | — | 0.25629 | +0.04149 | — |
| B2 recalibrated | 0.06098 | 0 | 0.42 | 0.21480 | 0 | 1.27 |
| Level 1 (Student-t) | 0.06043 | −0.00055 [−0.00097, −0.00007] | 0.79 | 0.21274 | −0.00206 [−0.00297, −0.00111] | 1.12 |
| **Stratified Cox (E1 selected)** | 0.06033 | −0.00065 [−0.00127, **+0.00005**] | **0.64** | 0.20901 | −0.00579 [−0.00846, −0.00342] | 1.14 |
| **Discrete-time hazard (E2 selected)** | 0.06026 | −0.00072 [−0.00138, +0.00009] | 0.95 | 0.20835 | **−0.00645 [−0.01011, −0.00292]** | **1.09** |

- **E1: no.** The CI of the selected Cox includes 0, and its slope (0.64) is out of the band.
- **E2: yes.** The discrete-time hazard repeats its validation result on a second out-of-sample period.

<p float="left">
  <img src="results/test_a/survival_reliability_E1.png" width="49%" alt="Test A reliability E1"/>
  <img src="results/test_a/survival_reliability_E2.png" width="49%" alt="Test A reliability E2"/>
</p>

*Figure 9. Reliability on Test A. For E2, every model sits above the diagonal: the observed rate (36.8%) is higher than any model trained on 2016–22 predicts (30–33%). The slopes are fine, but the level has drifted.*

### 6.5 The risk overlay (Phase 8 on validation, Phase 9 on Test A)

![Overlay CVaR differences](results/report/fig_overlay_cvar.png)

*Figure 10. Change in the worst-5% average trade return (CVaR 5%) when the day's top decile of predicted risk is excluded, with paired 95% CIs. Right of 0 means smaller tail losses.*

| Comparison | Validation Δ CVaR | Validation Δ mean | Test A Δ CVaR | Test A Δ mean | Decision |
|---|---|---|---|---|---|
| **R3 vs R1, E1 Cox exclusion (primary)** | −0.08 pt [−0.56, +0.51] | −0.07 pt | −0.06 pt [−0.51, +0.36] | +0.02 pt | **does not work** (both periods) |
| R3 vs R1, B2's P(E1) exclusion | −0.27 pt [−0.61, +0.09] | −0.04 pt | −0.20 pt [−0.53, +0.17] | +0.08 pt | descriptive |
| **R3 vs R1, E2 hazard exclusion (secondary)** | +2.70 pt [+2.19, +3.30] | +0.33 pt [+0.11, +0.51] | **+3.01 pt [+2.40, +3.75]** | **+0.42 pt [+0.15, +0.66]** | **works on Test A** |

**Why the E1 exclusion fails.** The decile with the highest predicted E1 risk is mostly *calm* stocks (the inverse σ effect), and calm stocks are not where the deep losses are.

**Why the E2 exclusion works.** A 30% crash is the loss an investor actually suffers. Excluding high-E2-risk names also cuts the share of trades losing 30% or more, by 1.44 pt on Test A.

<p float="left">
  <img src="results/overlay/overlay_book.png" width="49%" alt="Daily book, validation"/>
  <img src="results/test_a/overlay_book.png" width="49%" alt="Daily book, Test A"/>
</p>

*Figure 11. The 20-sleeve daily book at 3% cost: validation (left) and Test A (right). Every rule loses money.*

| Test A, 3% cost | Mean net return per trade | CVaR 5% | Share losing ≥ 30% | Max drawdown |
|---|---|---|---|---|
| R0 equal weight | −4.6% | −64.1% | 18.3% | 67% |
| R1 inverse volatility | −3.9% | −60.9% | 16.1% | 63% |
| R3, E2 exclusion | −3.5% | −57.9% | 14.7% | 62% |

Inverse-volatility weighting alone (R1 vs R0) improves CVaR by about 3 points, as much as the E2 exclusion adds on top of it. **No rule makes money**, consistent with the sibling's finding that nothing in this universe beats costs.

### 6.6 Extension: gradient-boosted discrete-time hazard (descriptive, `xgb/`)

This model was pre-registered (§9) **after** Phase 6, Phase 8 and Test A had been seen. Validation and Test A are therefore *descriptive* for it, and only Test B can confirm it.
- **Data:** one row per landmark per day, the 22 features + k.
- **Model:** XGBoost on a Colab T4 GPU, with depth-3 trees chosen by tuning on development (E1: 190 rounds, E2: 770).
- **Fitting:** fitted on development only, as a 3-seed ensemble.
- **Reproduction check:** B2 and level 2 reproduce the main project's numbers exactly (≤ 1.1e-13).

| | Δ Brier vs level 2 | Δ vs B2 | Uno's C: XGBoost / level 2 | Slope |
|---|---|---|---|---|
| E1 validation | −0.00076 [−0.00112, −0.00038] | −0.00164 [−0.00258, −0.00083] | 0.671 / 0.648 | 0.88 |
| E1 Test A | −0.00051 [−0.00096, −0.00013] | −0.00117 [−0.00163, −0.00065] | 0.682 / 0.655 | 0.82 |
| E2 validation | −0.00459 [−0.00627, −0.00308] | −0.00848 [−0.01061, −0.00657] | 0.679 / 0.663 | 0.98 |
| E2 Test A | −0.00679 [−0.00905, −0.00471] | −0.01325 [−0.01707, −0.00923] | 0.689 / 0.671 | 0.94 |

On both periods and both events, it passes the §7.3 rule against B2 **and** beats the selected level-2 model.

![Skill decomposition](results/report/fig_skill_decomposition.png)

*Figure 12. Brier skill over the constant Kaplan-Meier forecast, split by layer: the volatility forecast (B2), the additive feature model (level 2), and the boosted interactions (XGBoost).*

**Where the predictability comes from:**
- **E1 is barely predictable at all:** 3.5–4.3% skill in total, split roughly between volatility and features.
- **E2 is genuinely predictable:** 13–21% skill. About three-quarters comes from the volatility forecast, and the features (additive, then interactions) add the rest.

![XGBoost SHAP importance](results/report/fig_xgb_shap.png)

*Figure 13. Mean absolute SHAP contribution of each input to the daily hazard's log-odds (descriptive; correlated features share credit).*

- **E1** is driven by σ and the bar k, then by distance to the 200-day average, the 10/60-day volatility ratio and the market regime.
- **E2** is driven by k and σ, then by distance to the 200-day average, Bollinger width, recent extreme moves and breakouts.

**Cost.** Tuning took about 2.5 minutes on the GPU in total, and scoring Test A took under a minute on a CPU. The boosters are 0.2–0.9 MB each.

---

## 7. Discussion

**1. The answer depends on what "crash" means.**
- **E1:** once the threshold is scaled by the stock's own volatility, little is left to predict. The volatility forecast captures much of what is predictable, and the best model improves on the base rate by only about 4%.
- **E2:** a fixed 30% loss is substantially predictable (up to 21% skill). Most of that comes from volatility, but technical features add a real, replicated part.

**2. Volatility is the right baseline, and a strong one.** For both events, B2 is responsible for the largest share of skill wherever there is skill to have. A study that compared models only with the base rate (B0) would have credited the features with what volatility does.

**3. The E1 result is partly about model form.**
- **Pre-registered result:** level 2 failed for E1 (H0).
- **Extension (descriptive):** shallow boosted trees on the *same* features pass, mostly by fixing the calibration slope.
- **Reading:** additive and proportional-hazards forms are a real limitation for E1. The practical conclusion is unchanged, because E1's total predictability is very small.

**4. Calibration drifts with regimes.** The E2 rate went from 24% (development) to 28% (validation) to 37% (Test A). Every model fitted on 2016–22 and never refitted under-predicts later regimes:
- **slopes** (ranking and spread) stay usable;
- **intercepts** (level) do not.

That is the cost of the strict no-refit protocol, accepted before Test A. A pre-registered level-update rule is the natural next step.

**5. Useful for risk, not for return.** Excluding the names the E2 model ranks riskiest cuts tail losses by about 3 CVaR points, as much again as inverse-volatility weighting. The books still lose money: the models locate risk; they do not create an edge.

---

## 8. Threats to validity

| Threat | Mitigation / status |
|---|---|
| **Test A is not clean.** The sibling used the period, and a feasibility probe saw yearly rates and a σ-only C-index | Test A is labelled secondary; **Test B is the clean test** |
| **B2's recalibration was chosen after P4** (a rule gap) | Flagged in every document. Raw B2 is always reported; for E2, raw B2 is a stronger bar than recalibrated B2 on Test A (−0.0051), and the discrete-time hazard's gain over raw B2 is only about −0.0013 |
| **The secondary overlay comparison was chosen after validation** | Written down before Test A and labelled; confirmed once on Test A |
| **The extension was chosen with hindsight** | Pre-registered before its first fit, but after Phase 6, Phase 8 and Test A. Descriptive until Test B |
| **Multiplicity** (2 events, 8+ models, 8 overlay variants) | Decisions rest only on pre-registered comparisons; everything else is descriptive |
| **Test B power** | 6-month standard error of the paired difference: about 0.0007 (E1) and 0.0015–0.0036 (E2). The E1 gains (about 1 SE) are unlikely to be resolved; the E2 gains (2–6 SE) can be |
| **Overlapping landmarks** (consecutive days share windows) | All CIs use calendar-month blocks, paired across models |
| **Delisting treated as censoring** | Delistings mix failures and acquisitions; a dead-series sensitivity exists (E3) |
| **Process incidents** | A row-order bug invalidated trials 13–16 (found on development, fixed before validation, kept in the log). The Phase 7 timing check was stopped before any outcome |

---

## 9. Conclusion and perspectives

**Conclusion (provisional until Test B).**
- **E1:** in a point-in-time universe of US penny stocks, the timing of **volatility-scaled crashes is essentially a volatility question**, and the pre-registered verdict for this primary event is **H0**.
- **E2:** the risk of a **30% crash** within 20 days is substantially predictable. Technical features, especially relative volume, range width and recent extreme moves, **add replicated value beyond a strong recalibrated volatility forecast**.
- **Extension:** gradient-boosted trees extend that gain, and fix E1's calibration, but remain descriptive.
- **Overlay:** for a holder of such stocks, the E2 model is a useful **risk filter**, not a source of return.

**Next steps.**

| # | Item | Status |
|---|---|---|
| 1 | **Pre-register the Test B overlay comparison** for the extension: XGBoost E2 exclusion vs level-2 E2 exclusion vs R1 | **TODO, time-critical:** must be committed before any Test B data is downloaded |
| 2 | Build the Test B forward-data step (download, clean, universe, features, provenance) | To do before 2027-05-31 |
| 3 | **Test B, once, on or after 2027-05-31:** main models (§7.4) and the extension (§9.5); then make this report final | Scheduled |
| 4 | A pre-registered **level-update rule** for drift, next to the frozen fits | Proposal |
| 5 | Phase 7: random survival forest (ExtraSurvivalTrees probe pending), DeepSurv, WTTE-RNN on Colab | Optional |
| 6 | An **explainable boosting machine** (GA2M) as a glass-box version of the extension | Proposal |
| 7 | **SEC EDGAR** fundamentals and filing events (dilution, delisting notices, cash runway) | Separate pre-registration |

---

## Appendices

### A. Glossary

| Term | Meaning |
|---|---|
| Landmark | A stock-day from which the next 20 bars are followed; features are fixed at its close |
| IPCW Brier score | Mean squared error of the predicted P(crash by k), with censored landmarks handled by inverse-probability-of-censoring weights |
| Brier skill | 1 − Brier(model) / Brier(B0): the share of the base-rate forecast's error removed |
| Uno's C | Censoring-robust concordance index: the probability that a riskier-ranked landmark crashes first (0.5 = no ranking) |
| Calibration slope | Slope of the logistic regression of outcomes on the logit of predictions; 1 = right spread, below 1 = too spread out |
| CVaR 5% | Mean return of the worst 5% of trades |
| HAR | Heterogeneous autoregressive volatility model (1-, 5-, 22-day components) |
| Month-block bootstrap | Resampling whole calendar months, to respect dependence between overlapping landmarks |
| SHAP | Additive attribution of a tree model's prediction to its inputs |

### B. Reproducibility

| Step | Command | Commit |
|---|---|---|
| Design experiments | `uv run python -m penny_hazard.design pN` | see `design_log.csv` |
| Kaplan-Meier | `uv run python -m penny_hazard.km` | Phase 4 |
| Baselines | `uv run python -m penny_hazard.walkforward` | `d94e652` |
| Level 2 | `uv run python -m penny_hazard.models {ph-check, develop, validate}` | `28b0031`, `34fd9f8` |
| Overlay, validation | `uv run python -m penny_hazard.overlay` | `d99843c` |
| Test A | `uv run python -m penny_hazard.holdout test-a` | `ccc55ec` |
| Extension | `xgb/notebooks/xgb_colab.ipynb`; then, in `xgb/`, `uv run python -m penny_xgb.run {export-test-a, test-a}` | `b53ac63`, `9b07a32` |
| Report figures | `uv run python -m penny_hazard.report_figures` | this report |

**Verifying the setup:**
- `uv run pytest` runs 170 tests, and 10 more in `xgb/`.
- Every outcome run requires a clean git tree and logs its commit.
- Data provenance: `uv run python -m penny_hazard.provenance verify`.

### C. File index (`results/`)

| Folder | Contents |
|---|---|
| `results/design/` | P1–P7 experiment tables |
| `results/km/` | Kaplan-Meier tables and figures (Figures 3–5) |
| `results/baselines/` | Phase 5 walk-forward summaries, per-year table, reliability (Figure 6) |
| `results/models/` | PH check, level-2 development and validation summaries, coefficients |
| `results/overlay/` | Phase 8 overlay on validation (Figure 11, left) |
| `results/test_a/` | Test A survival and overlay (Figure 9; Figure 11, right) |
| `results/report/` | Figures built for this report from the committed tables (Figures 1, 2, 7, 8, 10, 12, 13) |
| `xgb/results/` | The extension's tuning, development, validation and Test A results, and the model manifest |
