# Problematics — design decisions to settle by experiment

> Each open design question of `PROJECT.md` is written here as an experiment with a **decision rule fixed before it is run**.
> All experiments belong to Phase 2 and must be closed before the tag `spec-frozen`.
> Last updated: 2026-10-23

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
| P3 | Primary event: volatility-scaled E1 (κ = 2) or fixed 30% E2? | P1, P2 | Development, σ-only ranking | Open |
| P4 | Which volatility forecast inside baseline B2? | P3 | Development walk-forward | Open |
| P5 | Training density: all landmarks or a subsample? | P2 | Compute only | Open |
| P6 | Mid-cap reference set thresholds | — | Counts (new download) | Open |
| P7 | Cost assumption for the risk-overlay book | — | External data (quotes) | Open, low priority |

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

**Decision.** —

---

## P4 — Volatility forecast inside baseline B2

**Question.** Which volatility forecast feeds the random-walk baseline?

**Options.** (a) trailing σ_t (no forecast); (b) EWMA (exponentially weighted moving average, RiskMetrics λ = 0.94); (c) pooled HAR (heterogeneous autoregressive model: log realized volatility over the next H bars regressed on its 1-, 5- and 22-day past values, one model for all stocks); (d) pooled HAR plus log price and log dollar volume.

**Why it matters.** B2 is the bar every model must beat. A weak baseline makes H1 easy to "confirm". Choosing the **strongest** baseline on development is conservative.

**Protocol (development walk-forward).** For each year y = 2018…2022: fit on landmarks with windows ending before year y (20-bar purge), evaluate on year y. Steps are Gaussian; Student-t steps are level 1, not part of this choice. Metrics: IPCW Brier score at k = H for the P3 primary event, and the calibration slope.

**Decision rule.** Choose the option with the lowest mean development Brier score. If it is within 1% of a simpler option, take the simpler one (order a < b < c < d). Its calibration slope must lie in [0.8, 1.2]; otherwise take the next option that passes.

Option (d) uses two non-volatility inputs. If it wins, H1 becomes "beyond a volatility *and liquidity* forecast", and this is stated in `PROJECT.md`.

**Decision.** —

---

## P5 — Training density: all landmarks or a subsample?

**Question.** Are all ~589k member-days used as training landmarks, or every m-th per series?

**Why it matters.** The discrete-time hazard model needs one row per landmark per bar at risk: about 589k × up to 20 ≈ 10M rows × 22 features. Overlap means each extra landmark adds little new information.

**Protocol (compute only, no outcomes).** Build the person-period table for development at m ∈ {1, 2, 5}. Record peak memory and fit time of a logistic model with the 22 features on synthetic random labels. Random labels give the cost without leaking any outcome.

**Decision rule.** Smallest m (densest data) whose fit uses < 50% of the machine's RAM and takes < 30 min. Cox models and evaluation always use all landmarks.

**Decision.** —

---

## P6 — Mid-cap reference set

**Question.** Which stocks form the descriptive comparison set for the level-0 Kaplan-Meier curves?

**Options.** Point-in-time filter on the landmark date: as-traded close ≥ $10 and 20-day median dollar volume ≥ $10M (draft), or ≥ $20M.

**Protocol (counts).** Download daily bars (Alpaca, SIP feed, split + raw, ported `download.py`) for a random sample of 1,500 active + inactive exchange-listed symbols not already in the panel. Count eligible symbols per day, per year.

**Decision rule.** Use the stricter threshold ($20M) if it keeps **≥ 300 eligible symbols on every day of every year**. Otherwise use $10M. If neither does, increase the sample to 3,000 symbols and repeat once.

This set is **descriptive only**: no hypothesis test depends on it.

**Decision.** —

---

## P7 — Cost assumption for the risk-overlay book (low priority)

**Question.** Is the 3% round trip realistic for this universe?

**Why it is low priority.** The pre-registered overlay comparison is R3 vs R1 on *per-trade* return distributions with the same holding rule. A flat cost per trade shifts every trade by the same amount: it changes the mean return of each rule but not the difference in expected shortfall between rules. Costs matter for absolute numbers, not for the decision.

**Protocol (if done).** Check whether the Alpaca free plan serves historical SIP quotes. To verify; not assumed. If it does, sample 300 member-days stratified by year and price bucket, read the quotes in the first 30 minutes after the open, and compute the median relative spread (ask − bid) / mid.

**Decision rule.** The main cost stays 3%. Sensitivity at 1% and 5% is always reported. If the measured median spread plus 0.5% slippage per side differs from 3% by more than a factor of 2, the measured value becomes the main cost and 3% a sensitivity run.

**Decision.** —
