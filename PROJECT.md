# Penny Stock Crash Hazard — Project Specification

> Research project: for a volatile US small cap ($0.50–$5) on a given day, what is the probability that it **crashes within the next 20 trading days** — and does anything predict that risk better than a **volatility forecast plugged into a random walk**?
> Status: **FROZEN 2026-10-23** at tag `spec-frozen` (end of Phase 2), before any model with the features was fitted. Machine-readable: `config/frozen.yaml`. Design decisions: `PROBLEMATICS.md` (summary below).
> Last updated: 2026-10-23

---

## 0. Relationship to `PenyStock_prediction` (separate project)

This is a **separate project** with its own repository, environment, `trials_log.csv` and holdout policy. It does **not** import the sibling package `penny_entry`.

- **Data is copied, not linked** (§2.1): a frozen snapshot of the sibling's processed data, with SHA-256 checksums and the source commit recorded in `PROVENANCE.md` (committed; `data/` itself is git-ignored).
- **Code is ported, not imported** (§2.2): the modules needed to download and clean *new* data the same way (forward test, mid-cap reference set) are copied at the source commit, renamed into `penny_hazard`, and keep their tests.
- Source: `C:\dev\PenyStock_prediction`, commit `1c7094c2102e1251aac7681cda8a2abbca6d3cbc` (2026-10-22, tag `grid-frozen` exists on an earlier commit).
- What the sibling found and this project builds on: no entry rule beats costs (`REPORT.md` there); the data pipeline, point-in-time universe and bias controls are reused as-is.

---

## 1. Objective

At each **landmark** — a universe member-day *t*, using only information available at the close of *t* — estimate the survival function S(k | x_t) = P(no crash within k trading days), for k = 1…20.

Why this target, after a negative entry-timing result: price *direction* is close to unpredictable, but *volatility* clusters and is predictable. Crash risk is therefore learnable — and the main danger is a model that looks good only because it re-encodes volatility.

### Pre-registered question

- **H1:** the best interpretable model (§6, level 2) improves the IPCW Brier score at k = 20 over the **recalibrated volatility-forecast random-walk baseline B2** (§6), with a 95% block-bootstrap CI excluding 0, on validation *and* on the forward test.
- **H0 (equally valid outcome):** crash timing in this universe is explained by a good volatility forecast; technical features add nothing measurable.

### Non-goals

- No entry signals and no profitability claim (the sibling project settled that). The risk overlay (§8) is evaluated as **risk reduction** only.
- **Delisting is not a target event**: Alpaca's inactive-asset list has no delistings in 2023–24, and delistings mix failures with acquisitions (no reason code). It is handled as censoring (§4.4).
- No fundamentals in the main study. Point-in-time fundamentals and filing events from SEC EDGAR are a **separate, later extension** (§10). FMP (Financial Modeling Prep) free tier is ruled out: 250 calls/day, weak delisted coverage, and its profile / shares-outstanding fields are not point-in-time.
- Deep learning is a comparison point, not the core approach (interpretability first).

### Design decisions (Phase 2, `PROBLEMATICS.md`, runs in `design_log.csv`)

| Id | Decision | Basis |
|---|---|---|
| P1 | **Low-based** drawdown (close-based = sensitivity) | Bad prints 1.5% of low-only events (< 15%) |
| P2 | **H = 20** (H = 10 = sensitivity) | ≥ 1,000 projected Test B events for both candidates |
| P3 | Primary **E1, κ = 2.0**; E2 secondary | σ-only Uno's C 0.350 (E1) vs 0.674 (E2); E1's C is below 0.5 (inverse σ effect), and E1 is also less mechanical on \|C − 0.5\| |
| P4 | B2 = **HAR + logistic recalibration** | No forecast passed the slope band (0.08–0.14); recalibration chosen by the project owner after seeing the result (rule gap) — flagged |
| P5 | **All landmarks** (m = 1), lbfgs logistic fit | 23 s, 5.8 GB peak (limit 8.4 GB); IRLS needs 11.2 GB |
| P6 | Mid-cap reference: close ≥ $10, median dollar volume ≥ **$20M** | ≥ 344 eligible symbols every day (sample of 1,500) |
| P7 | Overlay cost **3%** (1%, 5% sensitivity) | Measured 1.72% (median spread 0.72% + 1% slippage), within a factor 2 |

Known weakness recorded at the freeze: the design effect of the event rate under month blocks is ~585 (P2), so Test B (~6 months) carries few effective months; the paired Brier difference vs B2 should have a much smaller design effect (measured in Phase 5).

---

## 2. Data

### 2.1 Copied from the sibling project (snapshot 2016-01-04 → 2026-10-21)

| Source path (in `PenyStock_prediction`) | Size | Destination | Use |
|---|---|---|---|
| `data/processed/daily_panel.parquet` | 268 MB | `data/processed/` | Cleaned daily bars, 5,264,241 rows, 3,307 series. Split-adjusted OHLC (returns, events) + as-traded `close_raw`, `dollar_volume` (filters) |
| `data/processed/universe.parquet` | 11 MB | `data/processed/` | Point-in-time universe, 589,609 member-days; includes `sigma` (60-day σ excluding day t) |
| `data/processed/calendar.parquet` | 24 KB | `data/processed/` | Trading calendar |
| `data/processed/quality_report.parquet` | 100 KB | `data/processed/` | Record of cleaning cuts (filler bars, duplicates, discontinuities) |
| `data/raw/day_ref/IWM.parquet` | 148 KB | `data/raw/day_ref/` | Russell 2000 ETF — market regime feature |
| `data/reference/alpaca_assets_2026-10-22.parquet` | 732 KB | `data/reference/` | Active / inactive status — censoring sensitivity (§4.4) |
| `data/processed/lr/features.parquet` *(optional)* | 49 MB | `data/reference/sibling_features.parquet` | **Cross-check only**: ported features must reproduce it exactly (Phase 3 test); never a model input |

**Not copied:** `data/raw/day/` and `data/raw/day_raw/` (1.1 GB — only needed to re-run cleaning; stay in the sibling), hourly bars (events are close-based, §4), and everything entry-specific (`labels`, `events`, `controls`, `eval_*`, model pickles).

`PROVENANCE.md` records, per file: source path, source commit, SHA-256, row count, copy date. Phase 0 exit check recomputes the checksums.

### 2.2 Code ported from the sibling (copied at commit `1c7094c`, not imported)

| Sibling module | Ported as | Why |
|---|---|---|
| `download.py`, `reference.py` | same names | Alpaca client (`feed="sip"`, split + raw adjustment) for the forward-test data and the mid-cap reference set |
| `quality.py`, `universe.py` | same names | Clean and build the universe for new data **identically** |
| `triggers.add_trigger_features` + `experiments/LogisticRegression/features.py` | `features.py` | The 15 point-in-time features |
| matching `tests/test_*.py` | same names | Behaviour preserved |

### 2.3 New data

- **Forward test:** daily bars from 2026-10-22 onward (Alpaca, same pipeline). Never inspected before the single forward evaluation (§7).
- **Mid-cap reference set** (descriptive Kaplan-Meier comparison only, §6 level 0): exchange-listed symbols with as-traded close ≥ $10 and 20-day median dollar volume ≥ **$20M** (P6) on the landmark date (point-in-time; market cap is not used because shares outstanding are not point-in-time).
- **Phase-2 extension only:** SEC EDGAR (§10).

### 2.4 Inherited invariants

- Alpaca always `feed="sip"` (SIP = Securities Information Processor, the consolidated tape); IEX (Investors Exchange) is ~2–4% of the volume.
- Price and liquidity filters use as-traded prices (`close_raw`, `dollar_volume`); returns and events use split-adjusted prices.
- `series`, not `symbol`, is the unit (tickers are reused; series are cut at gaps > 30 days and at discontinuities). Nothing rolls across a cut.
- Known survivorship gap (sibling `REPORT.md` §7): no delistings before 2018 in Alpaca's inactive list, almost none in 2023–24; 327 un-queryable candidates.

---

## 3. Universe

Unchanged from the sibling project and **reused from `universe.parquet`**: at the close of t, NYSE / Nasdaq / NYSE American, as-traded close $0.50–$5, 20-day median dollar volume ≥ $500k, top 250 by 60-day σ (σ excludes day t). Fewer than 250 members per day before 2020 (cap does not bind) — accepted, reported.

**Landmark eligibility:** a member-day is a landmark if its series has ≥ 80 bars before t (warm-up of the TA-Lib indicators, §5). Share of member-days excluded: 5,503 of 589,609 (0.93%); 584,106 landmarks.

---

## 4. Events (target) — landmark design

### 4.1 Notation

- c_s = log of split-adjusted close of the series at bar s. Time k counts **bars of the series after t** (filler bars are already dropped).
- Running peak from the landmark: M_{t,k} = max_{0 ≤ j ≤ k} c_{t+j} (the peak **includes day t** and never looks before t — a pre-t peak would make stocks already down "half-dead" at t = 0).
- Log drawdown (main, **low-based**, P1): D_{t,k} = ℓ_{t+k} − M_{t,k−1}, with ℓ the log split-adjusted **low** — the bar's low against the highest close seen before that bar (from t on). Close-based sensitivity: c_{t+k} − M_{t,k}.
- σ_t = `sigma` from `universe.parquet`. Horizon **H = 20** bars.

### 4.2 Event definitions

| Id | Role | Event time T | Rationale |
|---|---|---|---|
| **E1** | **Primary** | first k ∈ [1, H] with D_{t,k} ≤ −κ·σ_t·√H, **κ = 2.0** | Volatility-scaled crash: under a driftless random walk with the stock's own σ, the probability is nearly the same for every stock, so the mechanical "volatile stocks fall more" effect is removed |
| E2 | Secondary (readable) | first k with D_{t,k} ≤ log(0.70) — a 30% drop from the running peak | The plain-language version |
| E2b | Secondary | same with log(0.50) | Severe crash |
| E3 | Secondary, separate target | first k with 5-day mean as-traded dollar volume < $50,000 | Liquidity death (rare, partly mechanical — reported, not the focus) |

**Low-based** (P1, decided 2026-10-23): bad prints were 1.5% of the events lows add, below the 15% that would have kept closes. Close-based events are the sensitivity run.

### 4.3 Event counts (counts only — no model, no features; development period 2016–22)

Frozen definitions (low-based, H = 20; development landmarks with the window inside the period, n = 341,776; `results/design/P2_counts.csv`, `P3_sigma_concordance.csv`):

| Event | Dev events (rate) | Validation events (rate) | Random walk, trailing σ, closes only |
|---|---|---|---|
| E1, κ = 1.5 | 68,199 (20.0%) | — | 16.4% |
| **E1, κ = 2.0** | **33,446 (9.8%)** | 9,819 (8.2%) | 5.2% |
| E1, κ = 2.5 | 18,027 (5.3%) | — | 1.3% |
| E2 (30%) | 73,096 (21.4%) | 33,074 (27.5%) | 23.1% (mean) |

Earlier draft, close-based, landmarks with a full 20-bar window, n = 350,285:

| Event | Observed rate | Driftless random walk with trailing σ |
|---|---|---|
| E1, κ = 1.5 | 15.3% | 19.7% |
| **E1, κ = 2.0** | **7.4%** (~26k events) | 6.6% |
| E1, κ = 2.5 | 4.0% | 1.8% |
| E2 (30%) | 16.5% | — |

κ = 2.0 kept by P3 (≥ 15,000 development events) — κ = 1.5 and 2.5 are reported as sensitivity, not selected on outcomes. The ratio observed / random walk rising with κ (0.8 → 1.1 → 2.2) is the fat-tail signature this project studies.

### 4.4 Censoring

- **Series ends before t + H** (delisting, ticker change, discontinuity cut) → right-censored at the last bar.
- **Data end** (2026-10-21 for the snapshot) → censored.
- **Informative censoring:** dead names likely crash before their data stops. Sensitivity: series that end with an **inactive** symbol (Alpaca list) are counted as E1 at their last bar (upper bound). Both versions reported.
- Landmarks whose window crosses a split boundary are **purged** (§7), not censored.

### 4.5 Overlap

Consecutive landmarks of the same series share up to 19 bars of their windows, and stocks on the same date share the market. Models are fitted on all landmarks; every uncertainty is a **moving block bootstrap by calendar month** of the landmark date (§7). A non-overlapping subsample (every 20th landmark per series) is reported as a robustness check.

---

## 5. Features (all from data ≤ close of t; frozen list of 22)

| Group | Features | Source |
|---|---|---|
| Ported (15) | sigma, log_rvol, clv, gap, ret_1_z, ret_5_z, ret_20_z, drawdown_20, breakout_20, breakout_55, dist_ma200, log_price, log_dollar_volume, vol_rank_pct, market_regime | sibling `features.py` |
| TA-Lib (4) | ADX 14, MFI 14, Bollinger band width (20, 2), MACD histogram (12, 26, 9) / ATR 14 | TA-Lib |
| Volatility dynamics (3) | σ_10 / σ_60 (volatility regime), jump_count_60 (days with \|r\| > 3σ in the last 60), max_abs_ret_z_20 (largest \|r\|/σ in the last 20) | new |

Selection rationale (measured 2026-10-23 on development data): RSI 14, ATR/close, distance to SMA 50, Bollinger %B and stochastic %K are 75–90% explained by the ported features (R² on ranks) and are **left out**. ADX (R² 0.13), MFI (0.51), band width (0.62) and MACD histogram / ATR (0.63) carry new information.

Rules:
- Computed per `series` on the **full series history** (not only member-days), so warm-up is complete before a stock enters the universe.
- Scale-free only (divide by ATR or close, or bounded indicators). Split-adjusted close and rescaled volume; never `close_raw` for indicators.
- **No centred / backward-shifted indicators** (e.g. DPO centred, Ichimoku chikou span).
- Phase 3 test: features at t are **identical when all data after t is deleted** (truncation test).

Definitions fixed in Phase 3 (details the frozen list left open; `src/penny_hazard/features.py`). r = daily log return of the split-adjusted close, σ_t = `sigma` (60 returns before t, excluding t):
- `bb_width_20_2` = (upper − lower) / middle band of Bollinger (20, 2) on the close (population std, as TA-Lib).
- `macd_hist_12_26_9_over_atr_14` = MACD histogram (12, 26, 9) / ATR 14; `adx_14`, `mfi_14` as TA-Lib (bounded 0–100; MFI on the split-consistent volume).
- `sigma_10_over_60` = std of the 10 returns before t (excludes t, like σ) / σ_t.
- `jump_count_60` = number of bars t−59…t with |r| > 3 σ_t; `max_abs_ret_z_20` = max |r| over t−19…t / σ_t (windows include t, like `ret_1_z`).
- TA-Lib indicators are recursive from the series start (Wilder / EMA smoothing); landmarks have ≥ 80 prior bars.

Measured on the 589,609 member-days: none of the 7 new features is missing; `max_abs_ret_z_20` is heavy-tailed (99.9% quantile 9.0, max 309.7 for a near-pegged stock) — models clip at training quantiles (Phase 6).

---

## 6. Modelling ladder

| Level | Model | Purpose |
|---|---|---|
| 0 | Kaplan-Meier: penny universe vs mid-cap reference; by year; by σ quintile | Descriptive only |
| B0 | Kaplan-Meier on training landmarks (same S(k) for everyone) | Floor |
| B1 | σ only (Cox on log σ_t) | "Is it just volatility?" |
| **B2** | **Recalibrated volatility-forecast random walk:** σ̂_{t,H} from a pooled HAR model (log realized variance over the next H bars regressed on log past 1-, 5-, 22-bar realized variance, smearing retransform), then p = P(crash by k) for a driftless (martingale) log-price random walk with daily Gaussian steps of size σ̂, from a Monte-Carlo lookup table over (threshold / σ̂, k); then **logistic recalibration** logit P = a + b·logit p, a and b fitted on each training set (P4). Raw B2 (no recalibration) always reported | **The bar to beat** — volatility forecast only; two fitted calibration parameters. P4 found the raw random walk badly calibrated for E1 (slope 0.14, predicted 8.6% vs 10.3% observed); the recalibration was chosen by the project owner after seeing that result (rule gap), and is flagged as such |
| 1 | B2 with Student-t steps (degrees of freedom fitted on development) | Fat tails without features |
| **2** | **Cox proportional hazards** on the 22 features (landmark covariates are fixed at t, so no time-varying machinery) and a **discrete-time hazard** logistic model (person-period rows, with spline terms for k and the main features) | **Interpretable core** — hazard ratios per feature |
| 3 | Random survival forest (scikit-survival; trained on a subsample of ≤ 50k landmarks) | Non-linearity / interactions check |
| 4 | DeepSurv (pycox) on the 22 features; WTTE-RNN (Weibull time-to-event recurrent network) re-implemented in PyTorch on the last 60 daily bars | Comparison only; must beat level 2 on validation to be discussed |

- Level 0 results (Phase 4, development 2016–2022 only; `results/km/`): P(crash by 20 bars), Kaplan-Meier with 95% month-block bootstrap CI —

  | | Penny (341,776 landmarks) | Mid-cap (2,053,631 landmarks) |
  |---|---|---|
  | E1 (κ = 2) | 9.8% [7.7, 12.2] | 11.3% [8.8, 14.3] |
  | E2 (30%) | 21.4% [17.8, 25.1] | 3.4% [2.0, 5.2] |

  Random walk on closes with the stock's own σ: 5.2% for E1. E1 falls steeply with σ quintile in **both** sets (penny 15.8% → 2.4%, mid-cap 17.0% → 6.2%); E2 rises with σ. Mid-cap set: close ≥ $10 and 20-bar median dollar volume ≥ $20M from (a) the copied penny panel's own mid-cap days (12.5% of member-days — stocks that later fell below $5) and (b) SIP downloads of the 3,534 other exchange-listed candidates (3,482 with bars), cleaned with the ported quality pipeline; 937–1,932 members per day.
- Baselines (Phase 5, development walk-forward 2018–2022, 260,131 test landmarks; `results/baselines/`, trials 1–12). IPCW Brier at k = 20, difference vs B2 (recalibrated) with 95% month-block CI:

  | Model | E1 Brier | Δ vs B2 [95% CI] | E1 calib. slope | E2 Brier | Δ vs B2 [95% CI] | E2 calib. slope |
  |---|---|---|---|---|---|---|
  | B0 Kaplan-Meier | 0.09236 | +0.00213 [+0.00155, +0.00276] | — | 0.19210 | +0.01678 [+0.01161, +0.02296] | — |
  | B1 Cox on log σ | 0.09063 | +0.00040 [−0.00031, +0.00122] | 1.79 | 0.17777 | +0.00246 [+0.00027, +0.00482] | 0.84 |
  | B2 raw | 0.09021 | −0.00002 [−0.00293, +0.00260] | 0.14 | 0.17122 | −0.00409 [−0.00938, +0.00063] | 0.47 |
  | **B2 recalibrated (the bar)** | **0.09023** | 0 | **0.99** | **0.17531** | 0 | **1.10** |
  | Level 1 (Student-t, recal.) | 0.08954 | −0.00069 [−0.00108, −0.00025] | 1.42 | 0.17254 | −0.00277 [−0.00457, −0.00126] | 0.91 |

  Uno's C at τ = 20: B2 0.672 (E1), 0.655 (E2); B1 0.674 / 0.640. B2 is well calibrated in slope for E1 but under-predicts the level (8.7% predicted vs 10.3% observed): every fold trains on earlier, calmer years. Design effect of the *paired* Brier difference under month blocks: 60–150 (E1); a 6-month Test B gives a standard error of the difference of about 0.0007–0.0025 for E1, so differences smaller than ~1.5–5% of the Brier score cannot be resolved there.
- Level 2 results (Phase 6, protocol §6.1; `results/models/`, trials 13–36):
  - **PH check** (development, α = 0.05/22): violated for both events (E1: 13 of 22 covariates reject, including σ, `log_rvol`, `market_regime`; E2: 14 of 22) → the Cox candidate is **σ-tercile stratified** for both.
  - **Development walk-forward** (2018–2022, reported only): no candidate's Brier CI vs B2 excludes 0 (E1 stratified Cox −0.00072 [−0.00156, +0.00018], discrete-time hazard −0.00045 [−0.00168, +0.00080]; E2 +0.00118 and −0.00002, both CIs straddle 0). Trials 13–16 are **invalid** (stratified Cox predictions in the wrong row order — lifelines returns stratified curves grouped by stratum; fixed in `a127b40`, re-run as trials 17–20); they are kept in the log.
  - **Validation (2023–2024, run once, all models fitted on development):**

    | Model | E1 Brier | Δ vs B2 [95% CI] | E1 slope | E2 Brier | Δ vs B2 [95% CI] | E2 slope |
    |---|---|---|---|---|---|---|
    | B0 Kaplan-Meier | 0.07685 | +0.00107 [+0.00062, +0.00154] | — | 0.20479 | +0.01869 [+0.01406, +0.02384] | — |
    | B1 Cox on log σ | 0.07564 | −0.00015 [−0.00071, +0.00050] | 1.82 | 0.18756 | +0.00145 [−0.00056, +0.00357] | 1.06 |
    | B2 raw | 0.07669 | +0.00090 [+0.00017, +0.00175] | 0.09 | 0.18637 | +0.00027 [−0.00270, +0.00286] | 0.68 |
    | **B2 recalibrated (the bar)** | **0.07578** | 0 | **0.56** | **0.18610** | 0 | **1.12** |
    | Level 1 (Student-t, recal.) | 0.07533 | −0.00045 [−0.00073, −0.00018] | 0.87 | 0.18549 | −0.00061 [−0.00106, −0.00020] | 0.99 |
    | Stratified Cox | **0.07490** (selected) | −0.00089 [−0.00164, −0.00014] | **0.75** | 0.18293 | −0.00318 [−0.00456, −0.00187] | 1.04 |
    | Discrete-time hazard | 0.07506 | −0.00072 [−0.00147, −0.00001] | 0.84 | **0.18221** (selected) | −0.00389 [−0.00548, −0.00252] | 0.97 |

    Uno's C (τ = 20): E1 B2 0.627, stratified Cox 0.648, discrete-time hazard 0.646; E2 B2 0.648, Cox 0.661, discrete-time hazard 0.663. Observed rates: E1 8.3%, E2 27.7%.
  - **§7.3 decision.** **E1 (primary): no** — the selected model (stratified Cox, lowest Brier) beats B2 with a CI below 0 but its calibration slope 0.75 is outside [0.8, 1.2]. The discrete-time hazard would pass both conditions (slope 0.84, CI upper bound −0.00001), but the rule binds to the selected candidate; this is reported, not acted on. **E2 (secondary): yes** — discrete-time hazard, Δ −0.00389 [−0.00548, −0.00252] (about 2% of the Brier score), slope 0.97. Both go to Test A / Test B (Phase 9) as the confirmatory tests.
  - Reading: the gains are small; B2 recalibrated is itself badly calibrated in slope on validation for E1 (0.56), so the E1 comparison is against a weakened bar. Every level-2 model leans on **relative volume** (`log_rvol`: hazard ratio about 1.2 per SD, strongest term in all four fits); σ keeps its inverse sign for E1 (Cox coefficient −1.04 within σ terciles). Coefficients: `results/models/validation_coefficients.csv`.
- Proportional-hazards check: Schoenfeld residuals; if violated, stratify by σ tercile.
- Level 2 uses the same 22 features for every event; no per-event feature selection.
- Discrete-time hazard: all development landmarks (P5, m = 1), lbfgs fit, standard errors from a chunked Hessian.

### 6.1 Level 2 protocol (written 2026-10-23, committed before any level-2 model saw an outcome)

Implementation: `src/penny_hazard/models.py`. Steps run once each, in this order, at a clean committed state:

1. **Proportional-hazards check** (`models ph-check`): Cox on the 22 features fitted to all development landmarks (windows inside 2016–2022), scaled Schoenfeld residuals vs rank of time, per covariate. **Violated** if any covariate has p < 0.05 / 22. If violated, the Cox candidate for that event is **stratified by σ tercile** (edges from the training set) — a rule, not an extra candidate.
2. **Candidates (two per event, same 22 features for E1 and E2):**
   - Cox PH (lifelines, Efron ties), stratified or not per step 1.
   - Discrete-time hazard: person-period rows (bars 1..T of each training landmark), unpenalized logistic (lbfgs): logit h(k|x) = η(x) + γ(k); cubic B-spline in k (5 knots); cubic B-splines (3 quantile knots) for 5 main features fixed a priori — `sigma` (volatility level), `sigma_10_over_60` (volatility regime), `ret_20_z` (momentum), `drawdown_20` (drawdown), `log_dollar_volume` (liquidity) — and the other 17 features linear.
   - Preprocessing per training set (ported from the sibling): winsorize at training 1% / 99%, median-impute with missing flags, standardize.
3. **Development walk-forward** (`models develop`): folds 2018–2022 as in Phase 5, both candidates vs B2 (recalibrated). Reported; nothing is selected here.
4. **Validation** (`models validate`, **run once**): every model (baselines B0, B1, B2 raw / recalibrated, level 1 raw / recalibrated, and both candidates) fitted on all development landmarks; evaluated on validation landmarks (window inside 2023–2024) dated from the 21st trading day of 2023 (20-bar embargo). **Selection:** the candidate with the lowest validation IPCW Brier at k = 20, per event. **Decision (§7.3):** the selected candidate adds value if its Brier difference vs B2 (recalibrated) has a 95% month-block bootstrap CI (1,000 replicates) entirely below 0 **and** its calibration slope lies in [0.8, 1.2]. E1 is the primary result, E2 secondary. All models × events are logged in `trials_log.csv`.

Validation both selects and tests, so its result is optimistic by construction; Test A and Test B (each run once, Phase 9) are the confirmatory tests of the selected model.

---

## 7. Validation and evaluation

### 7.1 Time split

| Period | Use |
|---|---|
| 2016–2022 | Development — expanding-window walk-forward by year |
| 2023–2024 | Validation — model choice, calibration, overlay thresholds |
| 2025-01-01 → 2026-10-21 | **Test A**, run once. **Caveat:** already used by the sibling project (different target), and a feasibility probe on 2026-10-23 computed yearly event rates and a σ-only C-index over all years. Reported as a secondary test |
| 2026-10-22 → (≥ 2027-04-30 landmarks; evaluated ≥ 2027-05-31) | **Test B (forward), the clean test**, run once |

- Never split randomly. Landmarks whose 20-bar window crosses a period boundary are purged; embargo 20 bars.

### 7.2 Metrics

| Metric | Role |
|---|---|
| **IPCW Brier score at k = 20** (IPCW = inverse probability of censoring weighting; censoring distribution estimated by Kaplan-Meier on training) | **Primary** |
| Integrated Brier score over k ∈ [1, 20] | Secondary |
| Uno's C-index (IPCW) at τ = 20; cumulative/dynamic AUC at k = 5 and 20 | Ranking |
| Calibration of 1 − S(20): decile reliability plot, calibration slope and intercept | Required — the overlay uses probabilities |
| Per-year breakdown | Regime artefacts |

Every metric gets a 95% **block bootstrap** CI (blocks = calendar months of the landmark date, 1,000 replicates). Reported as differences vs B2.

### 7.3 Decision rule (fixed now)

A model **adds value** if, on validation, its Brier score at k = 20 beats B2 with the 95% CI of the difference excluding 0 **and** its calibration slope lies in [0.8, 1.2]. Otherwise H0 stands for that model. The same test is then run once on Test A and once on Test B.

Every trial (event × model × setting × period) is appended to `trials_log.csv`.

### 7.4 Phase 9 protocol: Test A and Test B (written 2026-10-23, before any Test A code or run)

Owner decisions taken after validation (Phases 6 and 8) and **before Test A**:

1. **Models as fitted on development (2016–2022).** No refit on development + validation. Every model is fitted on all development landmarks, exactly as in the Phase 6 validation run and the Phase 8 overlay. The same fits serve Test A and Test B. The IPCW censoring curve G is the Kaplan-Meier curve of the development training set (`frozen.yaml`: `kaplan_meier_on_training`).
2. **Secondary overlay comparison added:** R3 with the exclusion score from the **Phase 6 selected E2 model** (discrete-time hazard, P(E2 by 20)) vs R1, under the same rule as the primary comparison. It is labelled *chosen after seeing validation* (the Phase 8 descriptive lead). The primary comparison stays R3 (E1 stratified Cox) vs R1.

Test sets *(fixed now)*:

- **Test A:** landmarks dated from the 21st trading day of 2025 (20-bar embargo, as for validation) through the trading day 20 bars before the data end (2026-10-21). Every 20-bar window therefore lies inside the copied data. Without this cut, the last landmarks would be censored by the end of the data, which training never sees, and IPCW with the development G would be biased. Run **once**. Already seen by the sibling project (different target) — a secondary test (§7.1).
- **Test B:** landmarks dated from the 21st trading day on or after 2026-10-22 through 2027-04-30, on new SIP data downloaded and cleaned with the ported pipeline (`download.py`, `quality.clean_panel`, universe, features) into its own folder under `data/derived/`. Evaluated once, on or after 2027-05-31. The same landmark rules apply: ≥ 80 prior bars, and windows inside the data.

What is reported, per test set:

- **Survival (§7.2, §7.3):**
  - All models of the validation run: B0, B1, B2 raw and recalibrated, level 1 raw and recalibrated, both level-2 candidates.
  - **Decision per event:** the Phase 6 selected model (E1 stratified Cox, primary; E2 discrete-time hazard, secondary) vs B2 (recalibrated). It adds value if the Brier-at-20 difference has a 95% month-block CI entirely below 0 **and** the calibration slope lies in [0.8, 1.2].
  - **H1 (§1)** requires the improvement on validation **and** on the forward test (Test B). For E1, validation already failed the slope band (Phase 6), so H1 cannot be confirmed for E1 whatever the tests show. They are still run and reported as written.
- **Overlay (§8.1 unchanged):** trades, per-day weights, metrics, 20-sleeve book, paired month-block CIs, 3% cost (1% / 5% sensitivity).
  - **Primary:** R3 (E1 Cox) vs R1.
  - **Secondary:** R3 (E2 discrete-time hazard) vs R1.
  - Descriptive: R3 with B2's P(E1), and the R2 variants vs R0.
- **Logging:** every model × event and rule × source is a trial in `trials_log.csv` (phase 9, period `test_a_2025_2026` / `test_b_2026_2027`). Outputs go to `results/test_a/` and `results/test_b/`. Code and tests are committed before each run, and each runs at a clean tree.

**Test A result (run once at `ccc55ec`, 102,248 landmarks 2025-02-03 → 2026-09-23, trials 45–68; full tables in `REPORT.md` §3, outputs `results/test_a/`):**
- **Survival.** E1, selected stratified Cox vs B2: Δ −0.00065 [−0.00127, +0.00005], slope 0.64 → **does not add value**. E2, selected discrete-time hazard: Δ −0.00645 [−0.01011, −0.00292], slope 1.09 → **adds value** (replicates validation).
- **Overlay.** Primary R3 (E1 Cox) vs R1: ΔCVaR −0.06 pt [−0.51, +0.36] → **does not work**. Secondary R3 (E2 discrete-time hazard) vs R1: ΔCVaR +3.01 pt [+2.40, +3.75], Δmean +0.42 pt [+0.15, +0.66] → **works**.

---

## 8. Risk overlay (risk reduction, not profitability)

The original framing's rule "halve the position if S(5) < 40%" would almost never fire: the 5-day base rate of a 30% dump is ~2%. Replaced by **relative** thresholds fixed on validation.

- **Reference book:** every landmark is a hypothetical entry at the t+1 open, held 20 bars (no barriers), 3% round-trip cost — the same cost convention as the sibling; P7 measured 1.72% (median quoted spread 0.72% + 0.5% slippage per side), so 3% is conservative; 1% and 5% are sensitivity runs.
- **Rules compared:** R0 equal weight · R1 inverse-volatility weight (σ̂ from B2) · R2 exclude the top decile of predicted P(E1 by 20) · R3 = R1 + R2.
- **Metrics:** mean return per trade, expected shortfall at 5% (CVaR, the mean of the worst 5% of trades), share of trades losing ≥ 30%, max drawdown of the daily book, all with block-bootstrap CIs.
- **Pre-registered comparison:** R3 vs R1. The overlay "works" if CVaR improves with the CI excluding 0 and the mean return is not lower.

### 8.1 Phase 8 protocol (written 2026-10-23, committed before the overlay is computed)

Implementation: `src/penny_hazard/overlay.py`, run once (`python -m penny_hazard.overlay`, clean tree) on **validation**. Points that §8 left open are fixed here; each is marked *(fixed now)*.

- **Trades.** One hypothetical trade per validation landmark of the Phase 6 evaluation (window inside 2023–2024, dated from the 21st trading day of 2023). Entry at the **open of bar t+1**, exit at the **close of bar t+20** of the same series — or at the last close if the series ends earlier (counted and reported) *(fixed now)*. Split-adjusted prices. Net return = exit / entry − 1 − cost, with the cost **subtracted** per trade as in the sibling project; 3% round trip, 1% and 5% as sensitivities.
- **Model inputs** (fitted on all development landmarks, exactly as in the Phase 6 validation run): σ̂ = B2's HAR volatility forecast (inverse-volatility weights only use its ratios across stocks); P(E1 by 20) = F(20) of the **Phase 6 selected E1 model** (σ-tercile stratified Cox) *(fixed now)*. R2 uses only its **ranking**, so its calibration-slope failure on validation does not enter.
- **Weights, per landmark date (the day's cohort)** *(fixed now)*:
  - R0: weight 1 per trade.
  - R1: ∝ 1/σ̂, rescaled so that the day's mean weight is 1.
  - R2: drop the ⌊n/10⌋ landmarks of the day with the highest P(E1 by 20) (the day's **top decile**; no exclusion on a day with fewer than 10 landmarks), weight 1 on the rest.
  - R3: R1's weights on R2's kept landmarks, rescaled to mean 1 over the kept landmarks.
  - The decile is **cross-sectional per day**: nothing is fitted, and the rule is immune to the level drift seen in Phases 5–6. This is how §8's "relative thresholds fixed on validation" is read; the same per-day rule carries unchanged to Test A / Test B.
- **Metrics** (pooled over all validation trades, weighted by the rule's weights): mean net return per trade; **CVaR 5%** = weighted mean of the worst 5% of total weight (fractional at the boundary); share of trades with net return ≤ −30%; **max drawdown of the daily book**.
- **Daily book** *(fixed now)*: 20 sleeves, each starting with 1/20 of capital. The cohort of landmark date t (calendar index i) belongs to sleeve i mod 20. On that day the sleeve puts its whole value into the cohort with the rule's weights normalized to sum 1, entering at the t+1 opens. Each trade is marked daily at its last close on or before that calendar day; the cohort is closed at the close of calendar day i+20, with the cost deducted then. A trade still holding bars after day i+20 because of missing bars is closed at its last close by that day; these trades are counted. A sleeve without a cohort holds cash. Max drawdown is the largest peak-to-trough fall of the summed value.
- **Confidence intervals:** calendar-month blocks of the landmark date, 1,000 replicates, seed 0, **paired** across rules (the same resample for all of them). Max-drawdown CIs resample calendar months of daily book returns, concatenated in drawn order.
- **Decision (§8, pre-registered).** The overlay **works** if and only if:
  - CVaR(R3) − CVaR(R1) > 0 with its 95% CI entirely above 0; **and**
  - mean(R3) − mean(R1) ≥ 0, taking "not lower" as the **point estimate** *(fixed now)*, with its CI reported.

  Because the cost is subtracted equally from every trade, both differences are the same at every cost level. The cost sensitivity moves only the levels and the ≤ −30% share.
- **Descriptive sensitivities (no decision).** R2 / R3 with the exclusion score taken from (a) **B2 recalibrated**'s P(E1 by 20), to separate exclusion by the feature model from exclusion by the volatility baseline; and (b) the **Phase 6 selected E2 model**'s P(E2 by 20) (discrete-time hazard), since E2, a 30% drop, is closest to the "losing ≥ 30%" metric. Costs 1% and 5%.
- **Logging.** Each rule × exclusion source at 3% cost is one trial in `trials_log.csv` (phase 8; Brier columns empty; metrics in JSON). Outputs go to `results/overlay/`. As a reproduction check, the run recomputes the validation Brier at 20 of the refitted models (B2 recalibrated, the E1 Cox and the E2 discrete-time hazard) and prints how far it is from the Phase 6 numbers.

### 8.2 Phase 8 results (validation, run once at `d99843c`; `results/overlay/`, trials 37–44)

The trades are 115,203 validation landmarks over 464 days; 4 trades ended early because their series ended. The refitted models reproduce the Phase 6 validation Brier exactly (0.07578 / 0.07490 / 0.18221).

At 3% cost, with 95% month-block CIs:

| Rule | Trades | Mean net return | CVaR 5% | Share ≤ −30% | Max drawdown of book |
|---|---|---|---|---|---|
| R0 equal weight | 115,203 | −3.66% [−6.95, −0.52] | −54.3% [−56.8, −51.7] | 13.3% | 66.7% |
| R1 inverse volatility | 115,203 | −3.23% [−6.45, −0.05] | −51.7% [−54.2, −49.3] | 11.9% | 62.7% |
| **R3 = R1 + exclude top decile of P(E1), stratified Cox** | 103,853 | −3.30% [−6.54, −0.24] | −51.8% [−54.2, −49.3] | 12.0% | 63.1% |
| R3 with P(E1) from B2 (sensitivity) | 103,853 | −3.26% | −52.0% | 12.1% | 62.7% |
| R3 with P(E2) from the discrete-time hazard (sensitivity) | 103,853 | −2.89% [−6.11, +0.33] | −49.0% [−51.7, −46.5] | 10.7% | 59.5% |

| Comparison | Δ mean [95% CI] | Δ CVaR 5% [95% CI] | Δ share ≤ −30% [95% CI] | Δ max drawdown [95% CI] |
|---|---|---|---|---|
| **R3 (E1 Cox) vs R1 — pre-registered** | **−0.07 pt [−0.19, +0.07]** | **−0.08 pt [−0.56, +0.51]** | +0.12 pt [−0.05, +0.27] | +0.4 pt [−1.1, +1.7] |
| R3 (B2's P(E1)) vs R1 | −0.04 pt [−0.14, +0.06] | −0.27 pt [−0.61, +0.09] | +0.17 pt [+0.02, +0.28] | +0.0 pt |
| R3 (E2 model) vs R1 | **+0.33 pt [+0.11, +0.51]** | **+2.70 pt [+2.19, +3.30]** | **−1.18 pt [−1.35, −1.02]** | **−3.1 pt [−4.2, −0.2]** |
| R2 (E2 model) vs R0 | +0.56 pt [+0.19, +0.86] | +4.16 pt [+3.25, +5.16] | −1.93 pt [−2.20, −1.64] | −5.2 pt [−7.0, −0.4] |

- **Decision (§8.1): the overlay does not work.** R3 vs R1 with the pre-registered E1 exclusion: ΔCVaR −0.08 pt, CI [−0.56, +0.51], includes 0; Δmean −0.07 pt < 0. Excluding the day's top decile of predicted P(E1) removes neither tail risk nor mean loss, with either the feature model or B2. This fits Phases 4–6: E1 is volatility-*scaled* and ranked *inversely* by σ, so its high-risk decile is mostly calm stocks, not the deep losers.
- **Descriptive (not a decision):** excluding by the E2 model's P(30% drop) clearly reduces tail risk. Against R1, CVaR improves by 2.7 pt and the share of ≥ 30% losers falls by 1.2 pt, with the mean slightly higher. The comparison was listed as a sensitivity before the run, but it is the third of three exclusion sources, so it is a lead for the confirmatory tests, not a result.
- Inverse-volatility weighting alone (R1 vs R0) is the largest effect on levels: mean +0.44 pt, CVaR +2.6 pt.
- Context: every rule loses money over validation (equal-weight book −62%, max drawdown 67%), consistent with the sibling project's finding that no entry rule in this universe beats costs. The overlay is judged on **risk reduction only**.

---

## 9. Bias checklist (verify at every phase)

- [ ] Copied data matches `PROVENANCE.md` checksums; ported code passes its tests.
- [ ] Every feature computed from data ≤ t (truncation test passes)?
- [ ] Event peaks start at t, never before?
- [ ] Split-adjusted prices for events/indicators, as-traded for filters?
- [ ] Censoring handled with IPCW; informative-censoring sensitivity reported?
- [ ] Time-ordered splits, purging, embargo; no random split?
- [ ] κ, H, features and decision rule frozen (tag `spec-frozen`) before any model is fitted?
- [ ] Test A and Test B each run once; Test A caveat stated?
- [ ] All trials logged?

---

## 10. Later extension (separate pre-registration): SEC EDGAR

SEC EDGAR (the US regulator's filing database) provides point-in-time data for free: the XBRL (eXtensible Business Reporting Language) "companyfacts" API gives every reported value with its **filing date**. Planned features: cash runway (cash / operating cash burn), share dilution (shares outstanding by filing date), and filing events — 8-K Item 3.01 (delisting notice), S-3 / 424B (share offerings). Known difficulty: ticker → CIK mapping for delisted names, inconsistent XBRL tags, foreign issuers filing 20-F instead of 10-Q.

---

## 11. Repository layout and environment

```
PennyStock_survival/
├── PROJECT.md            # this file
├── PROBLEMATICS.md       # design questions settled by experiment (Phase 2)
├── PROGRESS.md           # handoff log + roadmap (to create)
├── CLAUDE.md             # working rules (to create)
├── PROVENANCE.md         # copied files: source, commit, SHA-256, rows
├── pyproject.toml / uv.lock / .python-version
├── .env / .env.example   # ALPACA_API_KEY, ALPACA_SECRET_KEY
├── config/frozen.yaml    # κ, H, thresholds, features, splits, decision rule
├── data/                 # git-ignored
│   ├── raw/day_ref/      # IWM
│   ├── reference/        # Alpaca assets, sibling_features (cross-check)
│   ├── processed/        # copied: daily_panel, universe, calendar, quality_report
│   └── derived/          # new: landmarks, events, features, baselines, predictions
├── src/penny_hazard/
│   ├── download.py, reference.py, quality.py, universe.py   # ported
│   ├── events.py         # E1–E3, censoring (test-first)
│   ├── features.py       # 15 ported + TA-Lib + volatility dynamics
│   ├── baselines.py      # KM, σ-only, HAR + Monte-Carlo first-passage table
│   ├── models/           # cox.py, hazard_logit.py, rsf.py, deep/
│   ├── evaluate.py       # IPCW Brier, Uno's C, calibration, block bootstrap
│   └── overlay.py        # R0–R3
├── tests/
├── notebooks/            # EDA only, imports penny_hazard
├── design_log.csv        # runs of PROBLEMATICS.md experiments
└── trials_log.csv        # model trials (deflated Sharpe)
```

- `uv` only: `uv init --package --name penny-hazard` in place, `uv python pin 3.12`.
- Runtime: numpy, pandas, pyarrow, scipy, statsmodels, scikit-learn, lifelines, scikit-survival, ta-lib, alpaca-py, python-dotenv, pyyaml. Level 4 only: torch, pycox. Dev: pytest, ruff, jupyterlab, ipykernel, matplotlib.
- TA-Lib ≥ 0.8 ships Windows wheels with the C library bundled (`uv add ta-lib`).
- Windows console is cp874: printed output must be ASCII (inherited gotcha).

---

## 12. Phases (exit criteria)

| Phase | Work | Exit criterion |
|---|---|---|
| 0 | `uv` project, deps, copy data (§2.1), `PROVENANCE.md` | Checksums verified; 5,264,241 panel rows and 589,609 member-days load |
| 1 | Port modules + tests (§2.2) | Ported tests pass; universe rebuilt from the copied panel equals `universe.parquet` |
| 2 | `events.py` test-first (synthetic paths: crash first bar, crash last bar, no crash, series ends inside window, peak after t); event counts per period; experiments P1–P7 of `PROBLEMATICS.md` | Tests pass; every experiment has a decision; `config/frozen.yaml` committed; tag **`spec-frozen`** |
| 3 | `features.py` (22 features) | Truncation test passes; ported features equal `sibling_features.parquet` |
| 4 | Level 0 Kaplan-Meier (download mid-cap reference set) | Plots + table |
| 5 | Baselines B0, B1, B2, level 1 | B2 calibration on development walk-forward reported |
| 6 | Level 2 (Cox, discrete-time hazard); select on validation | Decision rule §7.3 applied; trials logged |
| 7 | Levels 3–4 (optional) | Compared with level 2 on validation |
| 8 | Risk overlay on validation | R3 vs R1 reported |
| 9 | Test A once; Test B once (≥ 2027-05-31); `REPORT.md` | Report written, positive or negative |

---

## 13. Open questions → `PROBLEMATICS.md`

The open design questions are settled by experiments in `PROBLEMATICS.md`, each with a decision rule written before it is run (development data or counts only, logged in `design_log.csv`): P1 close- vs low-based drawdown · P2 horizon H · P3 primary event (E1 vs E2) · P4 volatility forecast inside B2 · P5 training density · P6 mid-cap reference thresholds · P7 overlay cost. Values in this file marked "draft" are replaced by those decisions before `spec-frozen`.

---

## Glossary

| Term | Meaning |
|---|---|
| Landmark | A prediction origin: a member-day t, using only data ≤ t, with follow-up over the next H bars |
| S(k) | Survival function: probability of no event within k bars |
| Hazard | Instantaneous event rate given survival so far |
| Censoring | Follow-up ends before the event is observed (series ends, data end) |
| IPCW | Inverse probability of censoring weighting — reweights observed outcomes to correct for censoring |
| KM | Kaplan-Meier estimator — non-parametric S(k) |
| Cox PH | Cox proportional hazards — hazard = baseline × exp(linear score) |
| Discrete-time hazard | Logistic regression of "event at bar k, given none before" on person-period rows |
| RSF | Random survival forest |
| DeepSurv | Neural network replacing Cox's linear score |
| WTTE-RNN | Weibull time-to-event recurrent neural network (LSTM-based) predicting Weibull parameters |
| HAR | Heterogeneous autoregressive model of realized volatility (1-, 5-, 22-day components) |
| Brier score | Mean squared error of predicted event probability at a horizon |
| Uno's C | Censoring-robust concordance index (share of correctly ordered pairs) |
| CVaR | Conditional value at risk / expected shortfall — mean of the worst 5% outcomes |
| ADX | Average Directional Index — trend strength |
| MFI | Money Flow Index — volume-weighted RSI |
| MACD | Moving Average Convergence Divergence |
| ATR | Average True Range |
| SIP / IEX | Consolidated US tape / single exchange (~2–4% of volume) |
| EDGAR / XBRL / CIK | SEC filing database / machine-readable financial data / SEC company identifier |

## References

- Kaplan, E. L. & Meier, P. (1958). Nonparametric estimation from incomplete observations. *JASA*.
- Cox, D. R. (1972). Regression models and life-tables. *JRSS B*.
- van Houwelingen, H. C. (2007). Dynamic prediction by landmarking in event history analysis. *Scandinavian Journal of Statistics*.
- Ishwaran, H. et al. (2008). Random survival forests. *Annals of Applied Statistics*.
- Katzman, J. et al. (2018). DeepSurv. *BMC Medical Research Methodology*.
- Martinsson, E. (2016). WTTE-RNN: Weibull Time To Event Recurrent Neural Network. MSc thesis, Chalmers.
- Graf, E. et al. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Statistics in Medicine*.
- Uno, H. et al. (2011). On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *Statistics in Medicine*.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
- Magdon-Ismail, M. et al. (2004). On the maximum drawdown of a Brownian motion. *Journal of Applied Probability*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Sibling project: `C:\dev\PenyStock_prediction\REPORT.md` (2026-10-22).
