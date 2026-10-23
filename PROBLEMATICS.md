# Problematics — design decisions to settle by experiment

> Each open design question of `PROJECT.md` is written here as an experiment with a **decision rule fixed before it is run**.
> All experiments belong to Phase 2 and must be closed before the tag `spec-frozen`.
> Last updated: 2026-10-23. **All experiments closed; frozen at tag `spec-frozen`.**

## Rules for every experiment

1. **Data allowed:** event *counts* on any period, but *outcome-based* measurements (anything that compares a prediction with what happened) on the **development period 2016–2022 only**. Validation (2023–24), Test A (2025-01-01 → 2026-10-21) and Test B (forward) are never used to settle a design question.
2. **No model with the 22 features is fitted.** These experiments choose the *question* (target, horizon, baseline), not the *answer*. The only fitted objects allowed are the volatility baselines (B1, B2) and a σ-only ranking.
3. **Decision rule written first**, then run once. If the result falls in a tie zone, the stated default applies, with no second look.
4. Every run is appended to `design_log.csv` (experiment id, date, commit, setting, result). This file is separate from `trials_log.csv`, which counts model trials for the deflated Sharpe ratio.
5. When a decision is taken: record it in the experiment's **Decision** line, copy it into `PROJECT.md` and `config/frozen.yaml`, and mark it closed in the status table.

## Status

| Id | Question | Depends on | Type | Status |
|---|---|---|---|---|
| P1 | Close-based or low-based drawdown? | — | Development outcomes (event definition only) | **Closed: low-based** |
| P2 | Horizon H = 20 or 10 bars? | P1 | Counts | **Closed: H = 20** |
| P3 | Primary event: volatility-scaled E1 (κ = 2) or fixed 30% E2? | P1, P2 | Development, σ-only ranking | **Closed: E1, κ = 2.0** |
| P4 | Which volatility forecast inside baseline B2? | P3 | Development walk-forward | **Closed: HAR + logistic recalibration** (owner decision on a rule gap) |
| P5 | Training density: all landmarks or a subsample? | P2 | Compute only | **Closed: m = 1 (lbfgs)** |
| P6 | Mid-cap reference set thresholds | — | Counts (new download) | **Closed: $20M** |
| P7 | Cost assumption for the risk-overlay book | — | External data (quotes) | **Closed: 3%** |

Run order: P1 → P2 → P3 → P4 → P5; P6 and P7 are independent.

---

## P1 — Close-based or low-based drawdown?

**Question.** Is a crash detected on daily closes or on daily lows?

**Options.** (a) close-based (current draft); (b) low-based: D uses the bar's low against the running peak of closes.

**Why it matters.** A trader with a resting stop order is hit by the intraday low, so (b) is closer to real risk. But penny-stock lows contain bad prints (single trades far from the rest of the day), which create false crashes. Hourly bars are not available for the whole panel to tell them apart.

**Protocol (development, E2 = 30% drop, H = 20).**
1. Count E2 events under (a) and (b).
2. For **low-only** events (detected by (b), not by (a)), classify the triggering bar as a *spike* if: low ≤ threshold, close > threshold, **and** low < 0.8 × the bar's VWAP (volume-weighted average price, in `daily_panel`).
3. Report: share of spikes among low-only events, and the median time-to-event shift between (a) and (b).

**Decision rule.** If spikes are **≥ 20%** of the low-only events → (a) close-based is the main version and (b) a sensitivity run. If < 20% → (b) is the main version. Tie zone 15–25% → default (a).

**Result (2026-10-23, run once, `design_log.csv`).** Development, E2, H = 20, 341,776 landmarks: 56,438 close-based events, 73,096 low-based; 16,658 low-only events, of which 255 are spikes (**1.5%**; 1.2% of the 4,995 distinct trigger bars). Every close-based event is also low-based; median time shift 0 bars (mean 1.1).

**Decision.** **(b) low-based** is the main version (1.5% < 15%, outside the tie zone); (a) close-based is a sensitivity run. Note: the spike test (low < 0.8 × VWAP) only catches extreme prints; this is the rule as written.

---

## P2 — Horizon H = 20 or 10 bars?

**Question.** Over how many bars after the landmark is a crash counted?

**Options.** H = 20 (draft; equals the sibling's holding period and the overlay book) or H = 10 (less overlap between consecutive landmarks, faster forward-test resolution).

**Why it matters.** The horizon defines the target, the overlay book and the forward-test calendar. Longer H means more events but more overlap and slower resolution.

**Protocol (counts only).**
1. Per H, for the primary-event candidates (E1 at κ = 2, E2): number of events in development and validation.
2. Projected Test B events = expected forward landmarks (~125 trading days × ~250 members up to 2027-04-30) × the development event rate.
3. Design effect of overlap: ratio of naive to effective sample size, estimated from the event-count series by date (development only).

**Decision rule.** H = 20 unless the projected Test B events for the chosen primary event are **< 1,000** at H = 20 and **≥ 1,000** at H = 10. Otherwise H = 20 and H = 10 is a sensitivity run.

**Expected outcome (stated for honesty).** A longer horizon always gives more events, so the rule will almost certainly keep H = 20. The experiment mainly documents the counts and the effective sample size of Test B.

**Result (2026-10-23, low-based events per P1, `results/design/P2_counts.csv`).**

| H | Event | Dev events (rate) | Val events (rate) | Projected Test B events | Design effect (month blocks) |
|---|---|---|---|---|---|
| 20 | E1 κ = 2 | 33,446 (9.8%) | 9,819 (8.2%) | 3,058 | 585 |
| 20 | E2 | 73,096 (21.4%) | 33,074 (27.5%) | 6,683 | 763 |
| 10 | E1 κ = 2 | 28,335 (8.2%) | 8,311 (6.8%) | 2,572 | 374 |
| 10 | E2 | 27,231 (7.9%) | 12,817 (10.4%) | 2,472 | 482 |

The design effect is the variance of the development event *rate* under a calendar-month block bootstrap divided by the binomial variance. It is dominated by month-to-month swings of the crash rate (regimes), so a 6-month Test B carries only a few effective months. The H1 test compares paired Brier scores with B2, where common swings cancel, so its design effect should be far smaller; to be measured in Phase 5.

**Decision.** **H = 20** (≥ 1,000 projected Test B events for both candidates); H = 10 is a sensitivity run.

---

## P3 — Primary event: volatility-scaled (E1) or fixed 30% (E2)?

**Question.** Which event is the primary target of H1?

**Options.** E1: log drawdown ≤ −κ·σ_t·√H, κ = 2.0 (draft). E2: 30% drop from the running peak.

**Why it matters.** H1 asks whether anything beats volatility. If the primary event is already largely ranked by trailing σ, a high C-index only measures a mechanical effect. E2 is easier to explain; E1 isolates crash risk beyond volatility.

**Protocol (development, with P1 and P2 decisions applied).**
1. Event counts for E1 (κ ∈ {1.5, 2.0, 2.5}) and E2.
2. **σ-only ranking:** Uno's C-index (a censoring-robust concordance index; 0.5 = no ranking power) of −σ_t for each event, with a monthly block-bootstrap 95% CI.
3. Same for the driftless-random-walk probability with trailing σ (no forecast). This shows how much of each event the pure diffusion already explains.

Feasibility probe (2026-10-23, all periods, 60-bar window, Harrell's C): σ-only C = 0.645 for E2 (30%). Not a decision input: wrong window, and it included validation and test years.

**Decision rule.** Primary = the event with the **lower σ-only Uno's C** (the less mechanical one), provided it has **≥ 15,000 development events**. If the two C-indices differ by **< 0.02** → E2, for readability. κ stays 2.0 unless E1 at κ = 2.0 has < 15,000 development events, in which case κ = 1.5.

**Result (2026-10-23, run once; low-based events, H = 20, development, 341,776 landmarks; τ = 20; 200 calendar-month block-bootstrap replicates; `results/design/P3_sigma_concordance.csv`).**

| Event | Dev events (rate) | Random-walk mean P (trailing σ) | σ-only Uno's C [95% CI] | Random-walk C |
|---|---|---|---|---|
| E1 κ = 1.5 | 68,199 (20.0%) | 16.4% | 0.369 [0.342, 0.400] | 0.500 |
| **E1 κ = 2.0** | **33,446 (9.8%)** | 5.2% | **0.350 [0.320, 0.384]** | 0.500 |
| E1 κ = 2.5 | 18,027 (5.3%) | 1.3% | 0.332 [0.301, 0.367] | 0.500 |
| E2 (30%) | 73,096 (21.4%) | 23.1% | 0.674 [0.641, 0.701] | 0.674 |

The random-walk probability of E1 is the same for every stock (so C = 0.5 by construction); for E2 it is monotone in σ (same C as σ).

**Decision.** **E1, κ = 2.0** is the primary event; E2 is secondary. κ = 2.0 kept (33,446 ≥ 15,000).

**Caveat recorded with the decision.** The rule assumed C ≥ 0.5. E1's σ-only C is *below* 0.5: high-σ stocks have **fewer** volatility-scaled crashes (relative to their own σ, calm stocks crash more often). σ therefore still ranks E1, in reverse. Under the stricter reading |C − 0.5|, E1 is also the less mechanical event (0.150 vs 0.174, gap 0.024 ≥ 0.02), so the decision does not depend on the reading. Consequence for the models: an inverse σ effect is expected for E1, and B1 (Cox on log σ) is not a trivial baseline for it.

---

## P4 — Volatility forecast inside baseline B2

**Question.** Which volatility forecast feeds the random-walk baseline?

**Options.** (a) trailing σ_t (no forecast); (b) EWMA (exponentially weighted moving average, RiskMetrics λ = 0.94); (c) pooled HAR (heterogeneous autoregressive model: log realized volatility over the next H bars regressed on its 1-, 5- and 22-day past values, one model for all stocks); (d) pooled HAR plus log price and log dollar volume.

**Why it matters.** B2 is the bar every model must beat. A weak baseline makes H1 easy to "confirm". Choosing the **strongest** baseline on development is conservative.

**Protocol (development walk-forward).** For each year y = 2018…2022: fit on landmarks with windows ending before year y (20-bar purge), evaluate on year y. Steps are Gaussian; Student-t steps are level 1, not part of this choice. Metrics: IPCW Brier score at k = H for the P3 primary event, and the calibration slope.

**Decision rule.** Choose the option with the lowest mean development Brier score. If it is within 1% of a simpler option, take the simpler one (order a < b < c < d). Its calibration slope must lie in [0.8, 1.2]; otherwise take the next option that passes.

Option (d) uses two non-volatility inputs. If it wins, H1 becomes "beyond a volatility *and liquidity* forecast", and this is stated in `PROJECT.md`.

**Result (2026-10-23, run once; E1 κ = 2.0, low-based, H = 20; walk-forward 2018–2022; Gaussian steps, 1M Monte-Carlo paths; `results/design/P4_walk_forward.csv`).**

| Option | Mean IPCW Brier at k = 20 | Calibration slope (pooled) | Mean predicted / observed |
|---|---|---|---|
| (a) trailing σ | 0.09574 | undefined (constant prediction) | 5.2% / 10.3% |
| (b) EWMA | 0.09537 | 0.08 | 6.2% / 10.3% |
| (c) pooled HAR | **0.09158** | 0.14 | 8.6% / 10.3% |
| (d) HAR + liquidity | 0.09159 | 0.14 | 8.4% / 10.3% |

First choice by Brier: (c) HAR (lowest; (d) is not better). **No option passes the slope band [0.8, 1.2]**, and the rule does not say what happens then. Code check on a synthetic Gaussian random walk with the true σ: slope 1.02, predicted 32.5% vs observed 32.8% (the code is not the cause). Reading: under a random walk, P(E1) moves steeply with σ_t / σ̂, but the observed E1 rate hardly does; and the close-only random walk under-predicts low-based events (intraday dips, fat tails).

**Decision (2026-10-23, project owner, filling a gap in the rule after seeing this result).** **(c) pooled HAR** (first choice by Brier) **plus a logistic recalibration**: logit P(E1 by k) = a + b · logit(random-walk probability), with a and b refitted on the training landmarks of every walk-forward step (and on development for validation). Raw (un-recalibrated) B2 is always reported next to it. Rationale: an uncalibrated B2 would be a weak bar (any calibrated model beats it on Brier, making H1 close to automatic); recalibration keeps B2 a volatility-only model (no feature other than the forecast enters) while making it a strong bar. H1 now reads "beyond a recalibrated volatility-forecast random walk". Because this choice was made after the P4 numbers were seen, it is flagged as such in `PROJECT.md` and the report.

---

## P5 — Training density: all landmarks or a subsample?

**Question.** Are all ~589k member-days used as training landmarks, or every m-th per series?

**Why it matters.** The discrete-time hazard model needs one row per landmark per bar at risk: about 589k × up to 20 ≈ 10M rows × 22 features. Overlap means each extra landmark adds little new information.

**Protocol (compute only, no outcomes).** Build the person-period table for development at m ∈ {1, 2, 5}. Record peak memory and fit time of a logistic model with the 22 features on synthetic random labels. Random labels give the cost without leaking any outcome.

**Decision rule.** Smallest m (densest data) whose fit uses < 50% of the machine's RAM and takes < 30 min. Cox models and evaluation always use all landmarks.

**Result (2026-10-23, `results/design/P5_compute.csv`).** Machine: 16.7 GB RAM, 8 logical CPUs. 49 columns (intercept + 22 features + 26 spline columns), random normal features, random labels (p = 0.005), rows = min(H, n_follow) per development landmark (no outcome used). Peak = process working set of a worker that only builds and fits the model.

| m | Rows | lbfgs (scikit-learn): time / peak | IRLS GLM (statsmodels): time / peak |
|---|---|---|---|
| 1 | 6,828,211 | 23 s / 5.8 GB | 380 s / 11.2 GB |
| 2 | 3,422,395 | 11 s / 3.0 GB | 127 s / 11.6 GB |
| 5 | 1,379,896 | 4 s / 1.3 GB | 35 s / 8.4 GB |

A first run crashed (statsmodels IRLS at m = 1 in the same process as the loaded panel); the code was changed to measure the fit alone and to record failures, and both solvers were measured. The protocol names "a logistic model", not an implementation.

**Decision.** **m = 1** (all landmarks), with an **lbfgs** fit (8.4 GB limit; IRLS fails it at m = 1). Standard errors for hazard ratios come from one chunked Hessian after the fit.

---

## P6 — Mid-cap reference set

**Question.** Which stocks form the descriptive comparison set for the level-0 Kaplan-Meier curves?

**Options.** Point-in-time filter on the landmark date: as-traded close ≥ $10 and 20-day median dollar volume ≥ $10M (draft), or ≥ $20M.

**Protocol (counts).** Download daily bars (Alpaca, SIP feed, split + raw, ported `download.py`) for a random sample of 1,500 active + inactive exchange-listed symbols not already in the panel. Count eligible symbols per day, per year.

**Decision rule.** Use the stricter threshold ($20M) if it keeps **≥ 300 eligible symbols on every day of every year**. Otherwise use $10M. If neither does, increase the sample to 3,000 symbols and repeat once.

This set is **descriptive only**: no hypothesis test depends on it.

**Result (2026-10-23, `results/design/P6_eligible_per_year_n1500.csv`).** Random sample (seed 0) of 1,500 valid tickers of kind common / ADR / unknown from the 2026-10-22 Alpaca asset list, not in the panel; 1,478 returned bars (22 no data). Data under `data/derived/midcap_sample/n1500/`. Days counted from the 20th trading day of 2016 to 2026-10-21. Minimum eligible symbols on any day: **$10M: 462** (2016); **$20M: 344** (2016). Yearly minima for $20M rise from 344 (2016) to 601 (2026).

**Decision.** **$20M** (min 344 ≥ 300 on every day of every year); with as-traded close ≥ $10.

---

## P7 — Cost assumption for the risk-overlay book (low priority)

**Question.** Is the 3% round trip realistic for this universe?

**Why it is low priority.** The pre-registered overlay comparison is R3 vs R1 on *per-trade* return distributions with the same holding rule. A flat cost per trade shifts every trade by the same amount: it changes the mean return of each rule but not the difference in expected shortfall between rules. Costs matter for absolute numbers, not for the decision.

**Protocol (if done).** Check whether the Alpaca free plan serves historical SIP quotes. To verify; not assumed. If it does, sample 300 member-days stratified by year and price bucket, read the quotes in the first 30 minutes after the open, and compute the median relative spread (ask − bid) / mid.

**Decision rule.** The main cost stays 3%. Sensitivity at 1% and 5% is always reported. If the measured median spread plus 0.5% slippage per side differs from 3% by more than a factor of 2, the measured value becomes the main cost and 3% a sensitivity run.

**Result (2026-10-23, `results/design/P7_spreads.csv`).** The Alpaca free plan **does** serve historical SIP quotes. 300 member-days (2016–2024, stratified by year × as-traded price bucket < $1 / $1–2 / ≥ $2; quotes 09:30–10:00 ET on the member-day; no day hit the 10-page cap). Median relative spread **0.72%** (< $1: 0.96%, $1–2: 0.71%, ≥ $2: 0.47%). Measured round trip = 0.72% + 2 × 0.5% = **1.72%**, ratio to 3% = 0.57 (inside the factor-2 band).

**Decision.** Main cost stays **3%**; 1% and 5% sensitivity. (3% is conservative relative to the measured 1.7%.)
