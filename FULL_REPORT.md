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
11. [Appendices: glossary, reproducibility, file index, methods and theory](#appendices)

> **Reading guide.** Short **Background** notes (in grey boxes like this one) explain each technical idea where it first appears. **[Appendix D](#d-methods-and-theory)** gives the full equations and the theory behind them, with references.

---

## Executive summary

**Question.** For a volatile US small cap (\$0.50–\$5) on a given day, what is the probability of a **crash within the next 20 trading days**? Does anything predict it better than a **volatility forecast plugged into a random walk** (baseline **B2**)?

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

**Objective.** At each landmark t, using only information $x_t$ available at the close of t, estimate the survival function

$$S(k \mid x_t) = P(T > k \mid x_t) = P(\text{no crash within } k \text{ trading days}), \qquad k = 1, \dots, 20,$$

where $T$ is the bar of the first crash after t. Then assess whether features beyond volatility improve it. The quantity that is scored is its complement, the crash probability $F(20 \mid x_t) = 1 - S(20 \mid x_t)$.

| Hypothesis | Statement (pre-registered, `PROJECT.md` §1) |
|---|---|
| **H1** | The best interpretable model improves the IPCW Brier score at k = 20 over the **recalibrated volatility-forecast random walk B2**, with a 95% block-bootstrap CI excluding 0, on validation **and** on the forward test. |
| **H0** (equally valid) | Crash timing in this universe is explained by a good volatility forecast; technical features add nothing measurable. |

### 1.3 Why survival analysis

- **Timing matters, not just occurrence.** A crash on day 2 differs from one on day 19 for anyone holding a position. Survival models give the whole curve, P(crash by k) for every k.
- **Censoring is real.** Series end (delistings, data cuts), so some landmarks are not followed for 20 bars. Survival methods and **IPCW** (inverse probability of censoring weighting) use those landmarks correctly instead of dropping them.
- **Landmarking avoids look-ahead.** Each landmark uses only features at t, so features are fixed covariates, with no time-varying machinery that could leak the future.

> **Background: survival analysis in three equations.** Survival analysis models a *time to an event* $T$ (here, bars until the first crash). Three functions describe it, and each one determines the other two:
>
> - **Survival function:** $S(k) = P(T > k)$, the chance of no crash through bar $k$.
> - **Cumulative incidence:** $F(k) = 1 - S(k)$, the chance of a crash by bar $k$.
> - **Hazard:** $h(k) = P(T = k \mid T \ge k)$, the chance of a crash *on* bar $k$ for a stock that has not crashed yet.
>
> In discrete time, $S(k) = \prod_{j=1}^{k} \bigl(1 - h(j)\bigr)$: to survive to $k$, the stock must survive each bar in turn. Models usually describe the hazard, because covariates act on it in a simple way.
>
> **Censoring** means a landmark's follow-up stops before an event or the horizon, e.g. because the series ends. All we know is that $T$ is larger than the last bar observed. Dropping these landmarks would bias the crash rate, because they leave the sample for reasons linked to time. Treating them as "no crash" would bias it the other way. **IPCW** reweights the landmarks whose outcome *is* known by $1/\hat G$, where $\hat G(k)$ is the estimated chance of still being under observation at bar $k$. Each fully observed landmark then also stands in for comparable landmarks that were lost. See [D.1](#d1-survival-analysis-basics) and [D.7](#d7-evaluation-metrics).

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
| Universe | 589,609 point-in-time member-days: as-traded price \$0.50–\$5, plus the sibling's liquidity filters (`config/pipeline.yaml`) |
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

> **Background: landmarking.** A *landmark analysis* (van Houwelingen, 2007) starts a new, short follow-up at each chosen time point and uses only what is known at that point as covariates. One stock therefore contributes many overlapping landmarks, one per day. This keeps the models simple (fixed covariates, a 20-bar horizon) and makes look-ahead impossible by construction. The price is strong dependence between neighbouring landmarks, which the month-block bootstrap handles ([D.8](#d8-inference-block-bootstrap-pairing-and-design-effect)).

### 3.2 Crash events

The running peak **starts at t**, never before it. A crash is the first bar k whose **low** falls far enough below it. With $C$ the split-adjusted close and $L$ the low:

$$M_k = \max\bigl(C_t, C_{t+1}, \dots, C_{t+k-1}\bigr), \qquad D_k = \log \frac{L_{t+k}}{M_k},$$

$$T_{E1} = \min\Bigl\{k \in 1..20 : D_k \le -\kappa \, \sigma_t \sqrt{20}\Bigr\}, \quad \kappa = 2, \qquad T_{E2} = \min\Bigl\{k \in 1..20 : L_{t+k} \le 0.70 \, M_k\Bigr\}.$$

The same definitions in the notation of `events.py`:

```text
peak(k) = max(close_t, close_t+1, ..., close_t+k-1)        (running peak, from t)
drawdown(k) = log(low_t+k / peak(k))

E1 (primary)   : drawdown(k) <= -2.0 * sigma_t * sqrt(20)   volatility-scaled (kappa = 2)
E2 (secondary) : low_t+k <= 0.70 * peak(k)                  fixed 30% drop
E2b, E3        : 50% drop; liquidity death (5-bar dollar volume < $50k) - sensitivity only
```

σ_t is the 60-day volatility at t, computed only from data up to and including t: the standard deviation of the 60 daily log returns $r_s = \log(C_s / C_{s-1})$ before t.

> **Background: why $\sigma\sqrt{20}$.** In a random walk, the daily steps are independent, so their variances add. Twenty steps of standard deviation $\sigma$ have standard deviation $\sigma\sqrt{20}$, the "square-root-of-time" rule. E1 therefore asks for a drawdown of about two 20-day standard deviations ($\kappa = 2$). Because the threshold scales with each stock's own $\sigma$, a pure random walk would give *every* stock the same chance of an E1 crash. Any variation in the E1 rate is therefore something a random walk with trailing $\sigma$ does not explain. The time to cross a level like this is a **first-passage time** ([D.2](#d2-crash-events-as-first-passage-times)).

- **E1 asks:** "Did the stock fall much more than its own volatility predicts?"
- **E2 asks:** "Did the stock lose 30%?" That is closer to an investor's loss, but partly mechanical: volatile stocks reach 30% more easily.

### 3.3 Censoring

A landmark without a crash is censored at min(H, bars left in the series). Survivors followed for all 20 bars count as survivors at 20, not as censored. The IPCW weights come from a Kaplan-Meier estimate of the censoring distribution on the training set.

In symbols, landmark $i$ has a latent crash time $T_i^*$ and a censoring time $C_i$ (the bars left in its series). We observe

$$T_i = \min(T_i^*, C_i, 20), \qquad \delta_i = \mathbb{1}\{T_i^* \le \min(C_i, 20)\},$$

and the censoring survival function $G(k) = P(C > k)$ is estimated by Kaplan-Meier with the roles of event and censoring swapped. IPCW assumes that censoring is independent of the crash time given the covariates. Delistings could break that assumption, which is why the dead-series sensitivity (E3) exists (§8).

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
| **P6** | Mid-cap reference threshold | \$20M if ≥ 300 eligible stocks on every day | Minimum 344 at \$20M | **\$20M**, close ≥ \$10 |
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

> **Background: concordance and volatility mean reversion.** A **concordance index (C)** measures ranking alone: of all pairs where one landmark crashes before the other, it is the share where the model gave the earlier crasher the higher risk. A value of 0.5 is a coin toss, 1 is a perfect ranking, and *below* 0.5 means the ranking is systematically backwards. **Uno's C** reweights the pairs by $1/\hat G^2$ so that censoring does not distort the result ([D.7](#d7-evaluation-metrics)).
>
> **Mean reversion** is a well-documented property of volatility: unusually high volatility tends to fall back toward its long-run level, and unusually low volatility tends to rise. A stock with a high trailing σ will therefore, on average, move *less* than σ over the next 20 days, so a threshold of $2\sigma\sqrt{20}$ is harder to reach. For calm stocks the opposite holds. A good forecast $\hat\sigma$ predicts this pull back to the mean.

**P4: choosing the forecast inside B2** (walk-forward 2018–22, E1)

| Option | Mean IPCW Brier at 20 | Calibration slope | Mean predicted / observed |
|---|---|---|---|
| (a) trailing σ | 0.09574 | undefined | 5.2% / 10.3% |
| (b) EWMA (λ = 0.94) | 0.09537 | 0.08 | 6.2% / 10.3% |
| **(c) pooled HAR** | **0.09158** | 0.14 | 8.6% / 10.3% |
| (d) HAR + liquidity | 0.09159 | 0.14 | 8.4% / 10.3% |

*Options: (a) the trailing 60-day σ; (b) the RiskMetrics exponentially weighted variance $\hat\sigma_t^2 = \lambda \hat\sigma_{t-1}^2 + (1-\lambda) r_t^2$; (c) the HAR regression of §5.2; (d) HAR plus log price and log dollar volume. A calibration slope near 1 means the predicted probabilities are spread out by the right amount ([D.7](#d7-evaluation-metrics)).*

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

> **Background: a few of the features.** The `_z` returns are scaled by volatility: $\texttt{ret\_20\_z} = \log(C_t/C_{t-20}) / (\sigma_t\sqrt{20})$, so a value of 2 is a "two-sigma" move for that stock. The **close location value** is $\text{clv} = \bigl((C - L) - (H - C)\bigr) / (H - L)$, which runs from −1 (close at the low) to +1 (close at the high). **Bollinger width** is the width of the band of ±2 rolling standard deviations around the 20-day mean, relative to that mean: a measure of the recent range. **ADX** (trend strength), **MFI** (a volume-weighted RSI) and the **MACD histogram** (the gap between fast and slow moving averages, here divided by the average true range) are standard technical indicators. `sigma_10_over_60` above 1 means volatility is rising.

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

**How B2 works.** B2 has three steps, and none of them uses a feature other than the volatility forecast.

1. **Forecast the volatility (HAR).** A pooled HAR model regresses log realized variance over the next 20 bars on the log realized variance over the past 1, 5 and 22 bars:

   $$\log RV_{t+1:t+20} = \beta_0 + \beta_1 \log RV_t^{(1)} + \beta_2 \log RV_t^{(5)} + \beta_3 \log RV_t^{(22)} + \varepsilon_t, \qquad RV^{(m)}_t = \frac{1}{m}\sum_{j=0}^{m-1} r_{t-j}^2.$$

   The forecast is $\hat\sigma_t^2 = e^{\hat y_t} \cdot \overline{e^{\hat\varepsilon}}$. The second factor, the *smearing* correction, is needed because $E[e^{y}] \ne e^{E[y]}$.

2. **Random-walk crash probability.** A Monte-Carlo table gives the probability that a driftless random walk with daily step σ̂ crosses the crash threshold by bar k:

   $$p_k(z) = P\Bigl(\min_{j \le k}\bigl(W_j - \max_{i<j} W_i\bigr) \le -z\Bigr), \qquad W_j = Z_1 + \dots + Z_j,\; Z_i \sim N(0,1), \qquad z = \frac{b}{\hat\sigma_t},$$

   where $b$ is the crash depth in log units ($2\sigma_t\sqrt{20}$ for E1, $-\log 0.7$ for E2). Because of the scaling, one table over $(z, k)$ serves every stock and both events.

3. **Recalibrate.** A logistic recalibration per bar k is refitted on every training set:

   $$\operatorname{logit} P_k = a_k + b_k \operatorname{logit} p_k, \qquad \operatorname{logit} p = \log\frac{p}{1-p},$$

   and the result is made non-decreasing in $k$. The two parameters per bar fix the level ($a_k$) and the spread ($b_k$) of the random-walk probabilities. They do not change the ranking.

> **Background: why a random walk is the right null model.** The sibling project found that price *direction* is close to unpredictable. The natural null hypothesis for crashes is then "a driftless random walk whose step size is the best available volatility forecast": all crash risk comes from how much a stock moves, none from where it is heading. The **HAR** model (Corsi, 2009) is a simple and very strong volatility forecaster. It mixes daily, weekly and monthly components, which approximates the long memory of volatility with three linear terms. Beating B2 means finding information about crashes that is *not* already in the volatility forecast. Details in [D.2](#d2-crash-events-as-first-passage-times)–[D.4](#d4-recalibration).

**The level-2 models.** Preprocessing is fitted on the training set: winsorizing at 1% / 99%, median imputation with missing flags, then standardizing. A Schoenfeld test rejected proportional hazards for both events (13 and 14 of 22 covariates at α = 0.05/22), so by the pre-registered rule the Cox model is **stratified by σ tercile**. The discrete-time hazard models

$$\operatorname{logit} h(k \mid x) = \gamma(k) + \eta(x), \qquad \eta(x) = \sum_{j \in \text{linear}} \beta_j x_j + \sum_{j \in \text{spline}} f_j(x_j),$$

with cubic splines for $\gamma(k)$ and for the $f_j$ of 5 features chosen in advance (σ, the σ ratio, 20-day return, drawdown, dollar volume). It is fitted on all 6.8M person-day rows with lbfgs (P5).

> **Background: the two interpretable models.**
>
> - **Cox proportional hazards** (Cox, 1972): $h(t \mid x) = h_{0,s}(t)\, e^{\beta^\top x}$. A baseline hazard $h_{0,s}(t)$, left unspecified and separate for each σ tercile $s$, is multiplied by a risk factor. $e^{\beta_j}$ is the **hazard ratio**: a hazard ratio of 1.2 per SD means a one-SD-higher feature raises the daily crash hazard by 20%, at every bar. That "at every bar" is the *proportional hazards* (PH) assumption. **Schoenfeld residuals** test it: if a covariate's effect changes over $k$, its residuals trend with time. Stratifying by σ tercile drops the PH assumption for σ, the covariate that violates it most, by giving each tercile its own baseline. **Efron's method** handles the many landmarks that crash on the same bar (ties).
> - **Discrete-time hazard:** each landmark becomes one row per bar it is at risk ("person-period" rows), with outcome 1 on the crash bar and 0 before it. An ordinary logistic regression on these rows *is* the survival model: its likelihood is exactly the discrete-time survival likelihood. $\gamma(k)$ plays the role of the baseline hazard. The model does not need PH on the hazard scale.
> - **Preprocessing:** *winsorizing* clips each feature to its training 1st and 99th percentiles, so a few bad prints cannot dominate a linear model. *Splines* (piecewise cubic polynomials joined smoothly at knots) let a feature's effect bend without making the model a black box. See [D.5](#d5-cox-proportional-hazards) and [D.6](#d6-discrete-time-hazard).

### 5.3 Evaluation

| Metric | Role |
|---|---|
| **IPCW Brier score at k = 20** | Primary: the mean squared error of P(crash by 20), corrected for censoring |
| Integrated Brier over k = 1…20 | Secondary |
| Uno's C at τ = 20; cumulative/dynamic AUC at k = 5 and 20 | Ranking |
| Calibration slope and intercept of P(crash by 20) | Required: the overlay uses probabilities |

> **Background: what the metrics measure.** With $\hat F_i = \hat F(20 \mid x_i)$ the predicted crash probability and $y_i = \mathbb{1}\{T_i \le 20, \delta_i = 1\}$:
>
> - **IPCW Brier score** (Graf et al., 1999): the mean squared error of the probability, reweighted for censoring,
>
>   $$\mathrm{BS}(20) = \frac{1}{n}\sum_i \Bigl[\frac{\mathbb{1}\{T_i \le 20, \delta_i = 1\}}{\hat G(T_i^-)}\,(1 - \hat F_i)^2 + \frac{\mathbb{1}\{T_i \ge 20\}}{\hat G(20)}\,\hat F_i^{\,2}\Bigr].$$
>
>   Landmarks censored before 20 contribute 0, and their weight moves to the others through $1/\hat G$. A lower score is better. The Brier score rewards ranking and calibration together.
> - **Brier skill:** $1 - \mathrm{BS}(\text{model}) / \mathrm{BS}(\text{B0})$, the share of the constant forecast's error that the model removes. Because the Brier score of a constant forecast is about $\bar y(1-\bar y)$, rare events have small Brier scores. The differences in this report are therefore small in absolute value (thousandths) but not necessarily small in relative terms.
> - **Calibration slope and intercept:** fit $\operatorname{logit} P(y = 1) = \alpha + \beta \operatorname{logit} \hat F$ with IPCW weights. A perfect forecast has $\beta = 1$ and $\alpha = 0$. $\beta < 1$ means the predictions are *too extreme* (high ones too high, low ones too low); $\beta > 1$ means they are *too flat*. The intercept, and the comparison of mean predicted with mean observed, measure the *level*. The decision rule requires $\beta \in [0.8, 1.2]$, because the study is about usable probabilities, not only rankings.
> - **Cumulative/dynamic AUC at k:** the chance that a landmark that crashed by bar $k$ was ranked riskier than one still crash-free at $k$.
>
> Full definitions in [D.7](#d7-evaluation-metrics).

**Confidence intervals.** All CIs come from a **calendar-month block bootstrap** (1,000 replicates), **paired** across models: the same resampled months are used for every model. Paired differences cancel the common month-to-month swings that dominate crash rates.

> **Background: why month blocks, and what "design effect" means.** Landmarks on the same day share a market, and consecutive landmarks of one stock share 19 of their 20 bars. The 100,000+ landmarks are therefore far from independent. The bootstrap resamples whole **calendar months** with replacement and recomputes each statistic, so all within-month dependence stays inside each draw. The **design effect** compares the true variance with the variance independent data would give:
>
> $$\mathrm{DEFF} = \frac{\operatorname{Var}_{\text{block}}(\hat\theta)}{\operatorname{Var}_{\text{iid}}(\hat\theta)}, \qquad n_{\text{eff}} = \frac{n}{\mathrm{DEFF}}.$$
>
> A design effect of about 600, as P2 found for event counts, means that 100,000 landmarks carry about as much information as 170 independent ones. **Pairing** works because $\operatorname{Var}(A - B) = \operatorname{Var}(A) + \operatorname{Var}(B) - 2\operatorname{Cov}(A, B)$, and two models' errors move together from month to month. See [D.8](#d8-inference-block-bootstrap-pairing-and-design-effect).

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

> **Background: the overlay metrics.**
>
> - **Inverse-volatility weights:** within each day, $w_i = (1/\hat\sigma_i) / \sum_j (1/\hat\sigma_j)$. Each name then contributes roughly the same amount of risk, so the most volatile names get the smallest positions.
> - **CVaR 5%** (conditional value at risk, or expected shortfall): with trades sorted from worst to best, $\mathrm{CVaR}_{5\%} = E[R \mid R \le q_{5\%}]$, the average of the worst 5% of (weighted) trade returns. Unlike the 5% quantile (VaR), it measures *how bad* the tail is, not just where it starts. A higher (less negative) CVaR is better, so a positive Δ CVaR is an improvement.
> - **Max drawdown** of the 20-sleeve book: the book holds 20 staggered sleeves, each opened on one day and held 20 bars, so on any day it is fully invested. The max drawdown is the largest fall of its value from a previous high, $\max_t \bigl(1 - V_t / \max_{s \le t} V_s\bigr)$. See [D.9](#d9-overlay-metrics).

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

> **Background: where the power numbers come from.** With month blocks, the standard error of a paired difference shrinks roughly like $1/\sqrt{\text{number of months}}$, not $1/\sqrt{\text{number of landmarks}}$. The Test B standard error is the standard deviation of the *monthly mean* paired difference on development, divided by $\sqrt{6}$ for 6 months of Test B: $\mathrm{SE}_{B} = \mathrm{sd}(\bar d_{\text{month}}) / \sqrt{6}$. A difference is resolvable when it is about 2 standard errors from 0 (a 95% CI that excludes 0). See [D.8](#d8-inference-block-bootstrap-pairing-and-design-effect).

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

> **Background: gradient boosting and SHAP.** The extension keeps the discrete-time hazard's structure, with one person-period row per landmark per bar and a logistic link. It replaces the additive $\eta(x)$ with a sum of many small regression trees, $\operatorname{logit} h(k \mid x) = \sum_{m=1}^{M} \nu\, f_m(x, k)$. Each new tree is fitted to the gradient of the log-loss of the current ensemble, so it corrects what the previous trees got wrong (Friedman, 2001; XGBoost, Chen & Guestrin, 2016). A depth-3 tree splits on up to three variables along each path, so the model can learn **interactions** (e.g. "high relative volume matters only when σ is rising") that the additive and proportional-hazards forms cannot express. **SHAP values** (Lundberg & Lee, 2017) split one prediction into additive contributions, $f(x) = \phi_0 + \sum_j \phi_j(x)$, using Shapley values from cooperative game theory: each feature's average marginal contribution over all orders in which features could be added. Their mean absolute value ranks the features by importance. See [D.10](#d10-gradient-boosting-and-shap).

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

| Term | Meaning | More |
|---|---|---|
| Landmark | A stock-day from which the next 20 bars are followed; features are fixed at its close | [D.1](#d1-survival-analysis-basics) |
| Survival function S(k) | P(no crash through bar k); its complement F(k) = 1 − S(k) is the crash probability | [D.1](#d1-survival-analysis-basics) |
| Hazard h(k) | P(crash on bar k, given no crash before k) | [D.1](#d1-survival-analysis-basics) |
| Censoring | Follow-up ends before a crash or the horizon (series end); only "T > last bar seen" is known | [D.1](#d1-survival-analysis-basics) |
| Kaplan-Meier | Non-parametric estimate of S(k): the product over bars of (1 − crashes / landmarks at risk) | [D.1](#d1-survival-analysis-basics) |
| First passage | The first time a process crosses a level; E1 and E2 are first passages of the drawdown | [D.2](#d2-crash-events-as-first-passage-times) |
| HAR | Heterogeneous autoregressive volatility model (1-, 5-, 22-day components) | [D.3](#d3-volatility-forecasts) |
| Smearing | Duan's correction when converting a log-scale forecast back to levels: multiply by the mean of exp(residual) | [D.3](#d3-volatility-forecasts) |
| Recalibration | Logistic map logit P = a + b · logit p, fitted on training, that fixes a model's level and spread | [D.4](#d4-recalibration) |
| Proportional hazards | Assumption that a covariate multiplies the hazard by the same factor at every bar | [D.5](#d5-cox-proportional-hazards) |
| Hazard ratio | exp(β): the factor by which a 1-unit (here 1-SD) change multiplies the hazard | [D.5](#d5-cox-proportional-hazards) |
| Schoenfeld residuals | Per-event residuals of a Cox model; a trend over time signals a PH violation | [D.5](#d5-cox-proportional-hazards) |
| Stratification | Separate baseline hazards per group (here σ terciles), with shared coefficients | [D.5](#d5-cox-proportional-hazards) |
| Person-period data | One row per landmark per bar at risk; a logistic fit on it is a discrete-time hazard model | [D.6](#d6-discrete-time-hazard) |
| Winsorizing | Clipping a feature to fixed percentiles (here the training 1% and 99%) | [D.6](#d6-discrete-time-hazard) |
| Spline | Piecewise polynomial joined smoothly at knots; lets an effect be non-linear | [D.6](#d6-discrete-time-hazard) |
| IPCW Brier score | Mean squared error of the predicted P(crash by k), with censored landmarks handled by inverse-probability-of-censoring weights | [D.7](#d7-evaluation-metrics) |
| Brier skill | 1 − Brier(model) / Brier(B0): the share of the base-rate forecast's error removed | [D.7](#d7-evaluation-metrics) |
| Uno's C | Censoring-robust concordance index: the probability that a riskier-ranked landmark crashes first (0.5 = no ranking) | [D.7](#d7-evaluation-metrics) |
| Calibration slope | Slope of the logistic regression of outcomes on the logit of predictions; 1 = right spread, below 1 = too spread out | [D.7](#d7-evaluation-metrics) |
| Calibration intercept | The level part of that fit: whether predictions are too high or too low on average | [D.7](#d7-evaluation-metrics) |
| Month-block bootstrap | Resampling whole calendar months, to respect dependence between overlapping landmarks | [D.8](#d8-inference-block-bootstrap-pairing-and-design-effect) |
| Design effect | Variance under the real dependence ÷ variance if observations were independent | [D.8](#d8-inference-block-bootstrap-pairing-and-design-effect) |
| Effective sample size | n ÷ design effect: the number of independent observations the data is worth | [D.8](#d8-inference-block-bootstrap-pairing-and-design-effect) |
| CVaR 5% | Mean return of the worst 5% of trades | [D.9](#d9-overlay-metrics) |
| Inverse-volatility weighting | Position size proportional to 1/σ̂, so names contribute similar risk | [D.9](#d9-overlay-metrics) |
| Gradient boosting | An ensemble of small trees, each fitted to the errors (gradients) of the ones before | [D.10](#d10-gradient-boosting-and-shap) |
| SHAP | Additive attribution of a tree model's prediction to its inputs | [D.10](#d10-gradient-boosting-and-shap) |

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

### D. Methods and theory

This appendix states the theory behind each method in a few paragraphs, gives the equations, and says how the study implements them. Notation: landmark $i$, bars $k = 1, \dots, H$ with $H = 20$, observed time $T_i$, event indicator $\delta_i$, covariates $x_i$ fixed at the landmark's close.

#### D.1 Survival analysis basics

**Functions.** For a discrete event time $T \in \{1, 2, \dots\}$:

$$h(k) = P(T = k \mid T \ge k), \qquad S(k) = P(T > k) = \prod_{j=1}^{k}\bigl(1 - h(j)\bigr), \qquad F(k) = 1 - S(k).$$

The hazard is the natural scale for modelling: it is a conditional probability for a single bar, and the survival curve follows from it.

**Censoring.** The study has *right censoring* only: a landmark is followed until its series ends, a crash happens, or 20 bars pass. Survival methods are unbiased under *independent* (non-informative) censoring: given the covariates, the stocks that leave the sample have the same crash hazard as those that stay. Delisting could violate this, because failing firms delist, which is why the E3 / dead-series sensitivity exists.

**Kaplan-Meier.** With $d_j$ crashes on bar $j$ and $n_j$ landmarks still at risk at the start of bar $j$:

$$\hat S(k) = \prod_{j \le k}\Bigl(1 - \frac{d_j}{n_j}\Bigr).$$

A censored landmark counts in $n_j$ for every bar it was observed, then drops out, so it contributes information without being counted as a survivor or a crash. Swapping the roles of events and censorings gives $\hat G(k)$, the probability of still being observed after bar $k$. In `evaluate.py` (`censoring_km`), events on a bar are counted before censorings on the same bar, and survivors at $H$ are not censorings.

**Landmarking** (van Houwelingen, 2007). Instead of one follow-up per stock with time-varying covariates, a new follow-up starts at every landmark, using only $x_t$. Predictions are then *conditional on being in the universe at t*, which is what a user at t needs. The landmarks overlap heavily, so inference must account for the dependence ([D.8](#d8-inference-block-bootstrap-pairing-and-design-effect)).

#### D.2 Crash events as first-passage times

Let $c_s = \log C_s$ and $\ell_s = \log L_s$. E1 and E2 are both of the form "the first bar on which the low falls at least $b$ log units below the highest close seen since t":

$$T = \min\Bigl\{k : \ell_{t+k} - \max_{0 \le j < k} c_{t+j} \le -b\Bigr\}, \qquad b_{E1} = \kappa\,\sigma_t\sqrt{H}, \quad b_{E2} = -\log 0.70 \approx 0.357.$$

The definition is a **first-passage time** of the drawdown process. Under the B2 null model, log closes follow a driftless random walk $c_{t+k} = c_t + \hat\sigma_t \sum_{i \le k} Z_i$. Dividing by $\hat\sigma_t$ gives a unit random walk $W$. The crash probability then depends only on $z = b / \hat\sigma_t$ and $k$:

$$p_k(z) = P\Bigl(\min_{j \le k}\bigl(W_j - \max_{0 \le i < j} W_i\bigr) \le -z\Bigr).$$

For the simpler question "does $W$ ever fall $z$ below its *starting* point?", the reflection principle gives $P(\min_{j\le k} W_j \le -z) \approx 2\Phi(-z/\sqrt{k})$ for Brownian motion. The drawdown from a running peak happens more often than that, and it has no simple closed form in discrete time. `baselines.py` (`simulate_drawdown_table`) therefore simulates $10^6$ unit paths once and tabulates $p_k(z)$ on a grid $z = 0, 0.01, \dots, 12$. Every stock, threshold and event then needs only a table lookup.

**Why E1 and E2 behave differently.** For E1, $z = \kappa\sigma_t\sqrt{H}/\hat\sigma_t$. If $\hat\sigma_t = \sigma_t$, every landmark has the same $z$ and the same random-walk crash probability. Only the gap between the forecast and the trailing σ creates variation. For E2, $z = 0.357/\hat\sigma_t$ falls as volatility rises, so the random walk makes volatile stocks crash much more often. That is the mechanical part of E2 (P3: σ-only C = 0.674).

#### D.3 Volatility forecasts

Daily log return $r_s = c_s - c_{s-1}$. Realized variance over $m$ bars ending at t: $RV_t^{(m)} = \frac{1}{m}\sum_{j=0}^{m-1} r_{t-j}^2$.

- **Trailing σ:** the sample standard deviation of the 60 returns before t.
- **EWMA (RiskMetrics):** $\hat\sigma_t^2 = \lambda\hat\sigma_{t-1}^2 + (1-\lambda)r_t^2$ with $\lambda = 0.94$. Recent days get more weight, with an effective memory of about $1/(1-\lambda) \approx 17$ days.
- **HAR** (Corsi, 2009): an OLS regression of the log forward variance on log past variances at three horizons,

  $$\log RV_{t+1:t+H} = \beta_0 + \beta_d \log RV_t^{(1)} + \beta_w \log RV_t^{(5)} + \beta_m \log RV_t^{(22)} + \varepsilon_t.$$

  The idea is the *heterogeneous market hypothesis*: traders with daily, weekly and monthly horizons each react to volatility at their own scale. The sum of the three components imitates the slow, long-memory decay of volatility autocorrelation, with three linear terms only. Fitting on the log scale keeps forecasts positive and reduces the influence of extreme days. The model is "pooled": one set of coefficients for all stocks, fitted on the training landmarks. When the slopes sum to less than 1, $\beta_d + \beta_w + \beta_m < 1$, the forecast for a high-volatility stock lies below its recent level: this is how the model expresses mean reversion.
- **Smearing retransform** (Duan, 1983). A log-scale forecast $\hat y$ estimates $E[\log RV]$, but $e^{E[\log RV]} < E[RV]$ (Jensen's inequality). Without assuming normal errors, Duan's estimator multiplies by the mean of the exponentiated residuals: $\hat\sigma_t^2 = e^{\hat y_t}\cdot \frac{1}{n}\sum_i e^{\hat\varepsilon_i}$.
- **Student-t steps (level 1).** Daily returns have fatter tails than a normal distribution. Level 1 replaces $Z_i \sim N(0,1)$ with $Z_i = t_\nu \sqrt{(\nu-2)/\nu}$, scaled to unit variance so that $\hat\sigma$ keeps its meaning, with $\nu$ fitted to the training `ret_1_z`. Fat tails raise the chance of large single-day drops at the same variance.

#### D.4 Recalibration

A model can rank well but give probabilities that are too high, too low, too extreme or too flat. *Logistic recalibration* (Cox, 1958; Platt scaling in machine learning) fits a two-parameter map on the training set:

$$\operatorname{logit} P_k = a_k + b_k \operatorname{logit} p_k,$$

by IPCW-weighted maximum likelihood, separately for each bar $k$, using the landmarks whose status at $k$ is known. For $b_k > 0$ the map is increasing, so the ranking at each $k$ does not change, and Uno's C and the AUC stay essentially those of raw B2. The recalibrated curve is then made non-decreasing in $k$ with a running maximum, because a cumulative probability cannot fall. $b_k < 1$ shrinks over-dispersed raw probabilities toward the mean; raw B2 for E1 needed exactly this (raw slope 0.14).

#### D.5 Cox proportional hazards

**Model.** $h(t \mid x) = h_0(t)\exp(\beta^\top x)$. The baseline hazard $h_0$ is left unspecified, and the covariates shift it multiplicatively. $\exp(\beta_j)$ is the hazard ratio for a one-unit increase in $x_j$; features are standardized, so here one unit is one training SD.

**Estimation by partial likelihood** (Cox, 1972). At each event time, the probability that the landmark that crashed was the one to crash, among those at risk $R(T_i)$:

$$L(\beta) = \prod_{i:\,\delta_i = 1} \frac{\exp(\beta^\top x_i)}{\sum_{j \in R(T_i)} \exp(\beta^\top x_j)}.$$

$h_0$ cancels, so $\beta$ is estimated without modelling it; $h_0$ is then recovered by the Breslow estimator to produce $S(k \mid x)$. Daily bars create many ties (many landmarks crash on the same bar). **Efron's approximation** (1977) averages over the possible orderings within a tie, which is more accurate than Breslow's for heavy ties.

**Proportional hazards and Schoenfeld residuals.** The model assumes $h(t\mid x_1)/h(t\mid x_2)$ is constant in $t$. For each event, the *Schoenfeld residual* of covariate $j$ is the event's $x_j$ minus the risk-weighted mean of $x_j$ over the risk set. Under PH, the scaled residuals have no trend in time. Grambsch & Therneau (1994) test the correlation between the residuals and (the rank of) time. With 22 covariates the threshold is Bonferroni-corrected, $\alpha = 0.05/22$, so that the chance of *any* false rejection stays near 5%.

**Stratification.** If PH fails, each stratum $s$ gets its own baseline, $h(t \mid x, s) = h_{0,s}(t)\exp(\beta^\top x)$, with shared $\beta$. The partial likelihood becomes a product over strata. Stratifying by σ tercile, with edges from training, absorbs the strongest non-proportional effect without estimating a separate model per tercile.

#### D.6 Discrete-time hazard

**Person-period expansion.** A landmark observed for $T_i$ bars becomes $T_i$ rows $(i, k)$, $k = 1..T_i$, with outcome $y_{ik} = 1$ only on a crash bar. The likelihood of the discrete-time survival model factors as

$$L = \prod_i \Bigl[\prod_{k < T_i}\bigl(1 - h(k\mid x_i)\bigr)\Bigr] h(T_i\mid x_i)^{\delta_i}\bigl(1 - h(T_i\mid x_i)\bigr)^{1-\delta_i} = \prod_{i,k} h(k \mid x_i)^{y_{ik}}\bigl(1 - h(k\mid x_i)\bigr)^{1-y_{ik}},$$

which is exactly a Bernoulli likelihood over the rows (Allison, 1982). Any binary classifier with a logistic link fitted to these rows is therefore a valid survival model, and censoring needs no special treatment: a censored landmark simply has no row with $y = 1$.

**Specification.** $\operatorname{logit} h(k\mid x) = \gamma(k) + \eta(x)$, where $\gamma$ is a cubic B-spline in $k$ (5 knots), and $\eta$ has cubic B-splines with 3 quantile knots for 5 features fixed a priori, plus linear terms for the other 17. The model is unpenalized and fitted with lbfgs on about 6.8M rows. The additive logit form makes the odds ratio of a feature constant across bars. That is close to PH for rare events, but not the same assumption.

**Splines.** A cubic B-spline basis divides a variable's range at knots and fits a cubic polynomial in each piece, joined with continuous first and second derivatives. The effect of $x_j$ then becomes a smooth curve $f_j(x_j)$, estimated with a few coefficients and still easy to plot and interpret.

**Preprocessing.** Winsorize at the training 1% / 99%, impute missing values with the training median plus a 0/1 "was missing" flag, and standardize to mean 0 and SD 1. Every step is fitted on the training set only, so no information from the evaluation period leaks in.

#### D.7 Evaluation metrics

Let $\hat F_i(k)$ be the predicted P(crash by k) and $\hat G$ the training censoring curve.

**IPCW Brier score** (Graf et al., 1999; Gerds & Schumacher, 2006):

$$\mathrm{BS}(k) = \frac{1}{n}\sum_{i=1}^{n}\Bigl[\underbrace{\frac{\mathbb{1}\{T_i \le k,\ \delta_i = 1\}}{\hat G(T_i^-)}\bigl(1 - \hat F_i(k)\bigr)^2}_{\text{crashed by } k} + \underbrace{\frac{\mathbb{1}\{T_i > k\}}{\hat G(k)}\hat F_i(k)^2}_{\text{still alive at } k}\Bigr].$$

At $k = H$, survivors followed through all 20 bars count as alive. Landmarks censored before $k$ get weight 0. Under independent censoring, the weights make $\mathrm{BS}(k)$ an unbiased estimate of $E[(\mathbb{1}\{T \le k\} - \hat F(k))^2]$. The Brier score is a *proper scoring rule*: it is minimized in expectation by the true probabilities, so it cannot be gamed by shading forecasts. It decomposes into calibration and discrimination (refinement) parts, so it rewards both. The **integrated Brier score** is the mean of $\mathrm{BS}(k)$ over $k = 1..20$. **Brier skill** is $1 - \mathrm{BS}/\mathrm{BS}_{B0}$.

**Uno's C** (Uno et al., 2011), with risk score $\eta_i$ (here $\hat F_i(20)$):

$$C_\tau = \frac{\sum_{i}\sum_{j}\delta_i\,\hat G(T_i^-)^{-2}\,\mathbb{1}\{T_i < T_j,\ T_i \le \tau\}\,\mathbb{1}\{\eta_i > \eta_j\}}{\sum_{i}\sum_{j}\delta_i\,\hat G(T_i^-)^{-2}\,\mathbb{1}\{T_i < T_j,\ T_i \le \tau\}},$$

with ties in $\eta$ counted ½. Harrell's original C uses no weights, and its value then depends on the censoring pattern. The $\hat G^{-2}$ weights (one factor for each member of the pair) remove that dependence.

**Cumulative/dynamic AUC at k:** cases are landmarks with a crash by $k$ (weight $1/\hat G(T_i)$), controls are those still crash-free at $k$. It is the weighted probability that a case outranks a control.

**Calibration.** On landmarks with known status at 20, fit the IPCW-weighted logistic regression $\operatorname{logit}P(y_i = 1) = \alpha + \beta\operatorname{logit}\hat F_i(20)$. Then $\beta$ is the **calibration slope** (1 is ideal; < 1 too extreme, > 1 too flat) and $\alpha$ the intercept. The reliability plots show the same information non-parametrically: mean predicted vs IPCW-observed rate, by decile of prediction.

#### D.8 Inference: block bootstrap, pairing and design effect

**Month-block bootstrap.** Draw $M$ calendar months with replacement from the $M$ months in the sample. Each landmark gets a weight equal to the number of times its month was drawn, and every metric is recomputed with those weights (`evaluate.py`, `block_bootstrap`). Repeat 1,000 times and take the 2.5% and 97.5% percentiles. Resampling whole blocks keeps the within-month dependence intact: shared market shocks, and overlapping 20-bar windows. Calendar months are long compared with the 20-bar window, so most of the dependence lies within blocks. The method assumes that months are roughly independent of each other.

**Pairing.** For the difference $\Delta = \mathrm{BS}_A - \mathrm{BS}_B$, the same weights are used for both models in every replicate. Since $\operatorname{Var}(\Delta) = \operatorname{Var}(\mathrm{BS}_A) + \operatorname{Var}(\mathrm{BS}_B) - 2\operatorname{Cov}$, and both models do badly in the same turbulent months, the covariance is large and the CI of the *difference* is much narrower than the CIs of the two scores.

**Design effect** (Kish, 1965): $\mathrm{DEFF} = \operatorname{Var}_{\text{block}}/\operatorname{Var}_{\text{iid}}$, with effective sample size $n/\mathrm{DEFF}$. For equal clusters, $\mathrm{DEFF} \approx 1 + (m - 1)\rho$, with $m$ observations per cluster and intra-cluster correlation $\rho$. With thousands of landmarks per month, even a small $\rho$ gives a design effect in the hundreds. That is why precision depends on the number of months, and why a 6-month Test B has limited power.

**Multiplicity and pre-registration.** With many models, events and overlay variants, some comparisons will look significant by chance. The study controls this by making decisions *only* on comparisons written down before the data were seen (one selected model per event, one overlay rule), and by labelling everything else descriptive.

#### D.9 Overlay metrics

- **Trade return:** buy at the open of t+1, sell at the close of t+20 (or the last close if the series ends first), minus a round-trip cost $c$: $R_i = C_{t+20}/O_{t+1} - 1 - c$.
- **Weights:** R0 equal weight within the day; R1 $w_i \propto 1/\hat\sigma_i$. R2 and R3 first remove the day's top decile of predicted risk, then apply the R0 or R1 weights.
- **CVaR 5%:** sort the trades by return. CVaR is the weighted mean of the trades in the worst 5% of total weight, with the boundary trade counted fractionally. It is a *coherent* risk measure (Artzner et al., 1999; Rockafellar & Uryasev, 2000): unlike VaR, it accounts for the size of the losses beyond the quantile, and it rewards diversification.
- **Daily book and max drawdown:** the capital is split into 20 sleeves. On each day, one sleeve reinvests its whole value in that day's trades (weights summing to 1) and holds them for 20 bars, so the 20 sleeves are staggered by one day. The book value $V_t$ is the sum of the sleeves. $\mathrm{MDD} = \max_t\bigl(1 - V_t/\max_{s\le t}V_s\bigr)$.
- **Why inverse volatility reduces tail loss:** a position's loss scales roughly with $w_i\sigma_i$. Equalizing $w_i\sigma_i$ stops the most volatile names from dominating the worst outcomes, without any forecast of direction.

#### D.10 Gradient boosting and SHAP

**Boosting** (Friedman, 2001). The model is built as an additive sum $F_M(x) = \sum_{m=1}^{M}\nu f_m(x)$ of shallow trees. At each round, the new tree $f_m$ is fitted to the negative gradient of the loss at the current model. For the logistic loss, that gradient is $y - \hat p$, the residuals of the predicted probability. The learning rate $\nu$ shrinks each step. XGBoost (Chen & Guestrin, 2016) adds a second-order (Newton) step and regularization of the leaf weights, and runs efficiently on GPUs. On person-period rows with $k$ as an input, $F_M(x, k)$ is the logit of the daily hazard, so the model is still a discrete-time survival model (D.6), only with a flexible $\eta(x, k)$. Depth-3 trees allow up to three-way interactions, including interactions with $k$. That lifts the proportional-odds restriction of level 2. The number of rounds (E1 190, E2 770) was chosen by tuning on development only.

**SHAP** (Lundberg & Lee, 2017). For a prediction $f(x)$, the Shapley value of feature $j$ is its average marginal contribution over all orders in which features could be revealed:

$$\phi_j(x) = \sum_{S \subseteq N\setminus\{j\}} \frac{|S|!\,(|N|-|S|-1)!}{|N|!}\bigl[f_{S\cup\{j\}}(x) - f_S(x)\bigr], \qquad f(x) = \phi_0 + \sum_j \phi_j(x).$$

It is the only attribution that is additive, symmetric and gives zero to features that do not matter. TreeSHAP computes it exactly for trees in polynomial time. Two caveats: correlated features (σ and Bollinger width, say) share credit in ways that depend on the model, and SHAP describes the *model*, not a causal effect.

#### D.11 References

- Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology*.
- Artzner, P., Delbaen, F., Eber, J.-M., Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*.
- Chen, T., Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
- Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika*.
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society B*.
- Duan, N. (1983). Smearing estimate: a nonparametric retransformation method. *Journal of the American Statistical Association*.
- Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association*.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*.
- Gerds, T. A., Schumacher, M. (2006). Consistent estimation of the expected Brier score in general survival models with right-censored event times. *Biometrical Journal*.
- Graf, E., Schmoor, C., Sauerbrei, W., Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*.
- Grambsch, P. M., Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*.
- Kaplan, E. L., Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Rockafellar, R. T., Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Uno, H., Cai, T., Pencina, M. J., D'Agostino, R. B., Wei, L. J. (2011). On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *Statistics in Medicine*.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics*.
