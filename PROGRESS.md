# Handoff — Penny Stock Crash Hazard

> Progress log so a future session can resume without the original conversation.
> Specification: `PROJECT.md` · Design experiments: `PROBLEMATICS.md` · Copied data: `PROVENANCE.md`
> Last updated: 2026-10-23

## Current State

**What this is:** Survival-analysis study of crash timing in the sibling project's point-in-time universe of volatile US small caps. Core question: does anything beat a volatility-forecast random-walk baseline (B2)? "Done" = Phase 9 report written, positive or negative.

**▶ Next step:** Phase 5. Baselines on development walk-forward (2018–2022, same protocol as P4): B0 (KM on training), B1 (Cox on log σ_t), B2 (HAR forecast → random-walk table → logistic recalibration refit on each training set; raw B2 reported too), level 1 (Student-t steps, ν fitted on development). Start a `trials_log.csv`. First measure the design effect of the *paired* Brier difference (model − B2) under month blocks. Exit: B2 calibration on development walk-forward reported.

**Done & verified (Phase 4, 2026-10-23):**
- `midcap.py`: `download` (SIP split + raw of all 3,534 exchange-listed candidates not in the panel, seeded from the P6 sample; 3,482 with bars) and `build` (ported quality pipeline via the new `quality.clean_panel`; bars identical to panel bars dropped: 17,396; mid-cap members = close_raw ≥ $10 and 20-bar median dollar volume ≥ $20M with σ defined, **from the combined set** so that panel stocks keep their mid-cap days — 12.5% of member-days; 937–1,932 members per day; 3.53M landmarks, 2.08M in development). Outputs in `data/derived/midcap/`.
- `km.py`: discrete Kaplan-Meier (= lifelines), month-block bootstrap CIs (1,000 replicates), tables and 3 plots in `results/km/` (penny vs mid-cap; by year; by σ quintile). **Development landmarks only.**
- Findings: E1 by 20 bars 9.8% penny vs **11.3% mid-cap** (overlapping CIs) — volatility-scaled crashes are not a penny phenomenon; E2 21.4% vs 3.4%. The close-only random walk gives 5.2% for E1. The inverse σ gradient of E1 appears in both sets (penny Q1 15.8% → Q5 2.4%; mid-cap 17.0% → 6.2%), consistent with volatility mean reversion: a high trailing σ overstates the coming σ, so the E1 threshold is too wide — exactly what a forecast (B2) should correct. Year-to-year swings are large (2018 and 2020 high, wide CIs).

**Done & verified (Phase 3, 2026-10-23):**
- `features.py` now builds all 22 frozen features: 15 ported + `adx_14`, `mfi_14`, `bb_width_20_2`, `macd_hist_12_26_9_over_atr_14` (TA-Lib 0.8.2) + `sigma_10_over_60`, `jump_count_60`, `max_abs_ret_z_20`, per series on full history. Definitions written in `PROJECT.md` §5 (details the frozen list left open).
- Exit criterion met: truncation test passes on synthetic data (all 22) and on 25 random real series cut at a random member-day; the 15 ported features are still identical to `sibling_features.parquet`. Also tested: hand computations (jump count, max z, σ ratio, Bollinger width), scale invariance (prices × 10), names = `frozen.yaml`, panel σ = universe σ exactly.
- `uv run python -m penny_hazard.features` → `data/derived/features.parquet` (589,609 rows, about 26 s). No new feature missing on member-days; `dist_ma200` 6.7% missing (as before).
- Note for Phase 6: `max_abs_ret_z_20` is heavy-tailed (max 309.7, SMTA 2019-10-24, near-pegged stock); clip at training quantiles as the sibling did.

**Done & verified (Phase 2, 2026-10-23) — spec frozen (tag `spec-frozen`):**
- `events.py` (test-first, 20 tests): landmarks (≥ 80 prior bars: 584,106 of 589,609 member-days), forward paths per series, first passage from a peak that starts at t (close or low), E1/E2/E2b/E3, censoring at min(H, n_follow), dead-series sensitivity, periods + purge. `uv run python -m penny_hazard.events` writes `data/derived/landmarks_h20.parquet` and `event_counts.csv` (all periods, H = 20 and 10, close-based).
- `evaluate.py`: IPCW Brier, Uno's C, IPCW calibration (pooled rows), calendar-month block bootstrap; matches scikit-survival on test data. Survivors followed through H count as survivors at H (not censored).
- `baselines.py`: Monte-Carlo drawdown first-passage table (one table in units of σ), EWMA / HAR inputs, HAR with smearing. Verified: first-bar = normal tail, brute-force agreement, slope 1.02 on a synthetic random walk.
- `design.py`: P1–P7, decision rules as tested functions (`tests/test_design.py`); runs need a clean tree and append to `design_log.csv` (committed) with detail tables in `results/design/`.
- Decisions (details in `PROBLEMATICS.md`, summary in `PROJECT.md` §1): P1 low-based; P2 H = 20; P3 E1 κ = 2.0 primary; P4 HAR + logistic recalibration (**owner decision on a rule gap, after seeing the result — flagged**); P5 all landmarks, lbfgs; P6 mid-cap $20M; P7 cost 3%.
- `config/frozen.yaml` complete (splits, landmarks, events, B2, training, 22 feature names, evaluation, decision rule, overlay). 109 tests pass.

**Done & verified (Phase 1, 2026-10-23):**
- Ported from sibling commit `1c7094c` into `penny_hazard`: `download.py`, `reference.py`, `quality.py`, `universe.py`, `features.py` (= `triggers.add_trigger_features` + LR `features.py`), with tests (`test_download`, `test_reference`, `test_quality`, `test_universe`, `test_features`, `test_config`). 52 tests pass under pandas 2.3.3 (about 40 s, including two full-data tests).
- Port changes: config read from `config/pipeline.yaml` (sibling `grid.yaml` data + universe sections, unchanged values, asserted by `test_config.py`). Writers output to `data/derived/`, never `data/processed/`. `reference.py` refuses to overwrite an existing snapshot. `download.py --universe-only` takes `--universe PATH`. `gap_up_next` / `confirmed_next` (read bar t+1) **not ported**: look-ahead, unused by the 15 features.
- Exit criterion met: `uv run python -m penny_hazard.universe` rebuilds the universe from the copied panel in about 12 s → `data/derived/universe.parquet`. Equal to the copy: 589,609 rows, 0 membership differences, 0 rank mismatches, max |diff| 0.0 on sigma, close_raw, median_dollar_volume. Asserted by `test_universe_rebuilt_from_copied_panel_equals_copy`.
- Bonus (part of the Phase 3 exit, done early): `uv run python -m penny_hazard.features` → `data/derived/features_ported.parquet`. The 15 features are **identical** to `sibling_features.parquet` (`assert_frame_equal` on the whole table, in `test_ported_features_equal_sibling_table`).
- pandas < 3 caused no porting problems; the lifelines question is still open but no longer pressing.

**Done & verified (Phase 0):**
- `uv` package `penny-hazard` (src layout, Python 3.12 pinned), runtime + dev dependencies locked in `uv.lock` (138 packages).
- Data snapshot copied from the sibling (commit `1c7094c`, clean working tree): 7 files, about 340 MB. SHA-256, sizes and row counts are in `provenance.json` / `PROVENANCE.md`. `provenance verify` passes.
- Exit criterion met: `daily_panel` 5,264,241 rows, `universe` 589,609 member-days (asserted by `tests/test_provenance.py`).
- `.gitignore` (`.env`, `data/`, `.venv`, caches), `.env.example`, `.env` copied from the sibling (git-ignored).

**In progress:** none.

**Blockers / open questions:**
- Findings to carry into Phases 5–6: (1) σ ranks E1 *inversely* (Uno's C 0.35): calm stocks crash more relative to their own σ, so B1 is not trivial for E1. (2) The raw random walk under-predicts low-based E1 (8.6% vs 10.3%) — partly because it simulates closes only; Level 1 (Student-t) may help. (3) Design effect of the event rate ~585 under month blocks: measure the design effect of the *paired* Brier difference vs B2 early in Phase 5, it decides how informative Test B can be.
- New frozen choice not in the draft spec: 1,000 bootstrap replicates for final CIs (design experiments used 200).
- pandas < 3 (lifelines constraint). It did not hurt porting (Phase 1). Alternative if needed later: drop lifelines and use scikit-survival + statsmodels `PHReg`. Not decided.
- `download.py` and the quality pipeline (`quality.clean_panel`) have now run end to end on the mid-cap download (Phase 4), into `data/derived/midcap/`. The forward test (Test B) will reuse them with its own output folder.

**Key decisions (do not re-litigate):**
- Separate project. Data copied with checksums, code ported, never import `penny_entry`.
- Copied: daily_panel, universe, calendar, quality_report, IWM, Alpaca assets, sibling features (cross-check only). Not copied: raw daily/hourly bars and entry-specific outputs.
- Landmark design: every universe member-day with ≥ 80 prior bars; follow-up H bars (draft H = 20).
- Delisting is censoring, not an event. FMP ruled out; SEC EDGAR only as a later extension.
- TA-Lib for indicators. Features: 15 ported + ADX, MFI, Bollinger width, MACD histogram / ATR + 3 volatility-dynamics features. RSI, ATR/close, distance to SMA 50, %B and stochastic were left out as redundant (R² 0.75–0.90 vs existing features).
- B2 (volatility forecast + driftless random walk) is the bar to beat. Decision rule in `PROJECT.md` §7.3.
- Design questions are settled only by `PROBLEMATICS.md` experiments with rules written first.

**Where things live:**
- Spec `PROJECT.md` · problems `PROBLEMATICS.md` · data record `provenance.json` · inherited pipeline config `config/pipeline.yaml` · frozen config `config/frozen.yaml` · design runs `design_log.csv` + `results/design/` · model trials `trials_log.csv` (created at first model trial, Phase 5).
- Derived outputs (git-ignored, reproducible): `data/derived/universe.parquet`, `features.parquet` (22 features), `landmarks_h20.parquet`, `event_counts.csv`, `midcap_sample/n1500/` (P6 download), `midcap/` (raw downloads, cleaned download panel, mid-cap universe, mid-cap and penny landmarks with E1/E2/E2b/E3).
- Committed results: `results/design/` (P1–P7), `results/km/` (Phase 4 tables + plots).
- Verify state: `git log --oneline`, `uv run pytest`, `uv run python -m penny_hazard.provenance verify`.

---

## Roadmap (step by step)

Each phase has an exit criterion. Do not start a phase before the previous one's exit criterion is met.

### Phase 0 — Setup ✅
- [x] `uv init --package --name penny-hazard` in place; `uv python pin 3.12`
- [x] Runtime deps: numpy, pandas (< 3), pyarrow, scipy, statsmodels, scikit-learn, lifelines, scikit-survival, ta-lib, alpaca-py, python-dotenv, pyyaml
- [x] Dev deps: pytest, ruff, jupyterlab, ipykernel, matplotlib
- [x] `penny_hazard.provenance` (copy / verify) + tests; snapshot copied
- [x] `CLAUDE.md`, `PROGRESS.md`, `.gitignore`, `.env.example`
- **Exit:** checksums verified; 5,264,241 panel rows and 589,609 member-days load ✅

### Phase 1 — Port sibling code ✅
- [x] Port `download.py`, `reference.py`, `quality.py`, `universe.py` + tests
- [x] Port feature code into `features.py` (15 features) + tests
- [x] Rebuild universe from the copied panel
- **Exit:** ported tests pass; rebuilt universe equals `universe.parquet` ✅ (exact)

### Phase 2 — Events and design decisions ✅
- [x] `events.py` test-first (synthetic paths: crash on first bar, crash on last bar, no crash, series ends inside window, peak after t)
- [x] Event counts per period
- [x] Experiments P1 → P2 → P3 → P4 → P5, then P6, P7 (`PROBLEMATICS.md`), logged in `design_log.csv`
- [x] Write `config/frozen.yaml`; update `PROJECT.md`; tag `spec-frozen`
- **Exit:** every experiment has a decision ✅; tag `spec-frozen` pushed ✅

### Phase 3 — Features ✅
- [x] `features.py`: 15 ported + 4 TA-Lib + 3 volatility dynamics, computed per series on full history
- **Exit:** truncation test passes; ported features equal `sibling_features.parquet` ✅

### Phase 4 — Descriptive Kaplan-Meier ✅
- [x] Download the mid-cap reference set (P6 thresholds)
- [x] KM: penny vs mid-cap, by year, by σ quintile
- **Exit:** plots + table ✅ (`results/km/`)

### Phase 5 — Baselines
- [ ] B0 (KM), B1 (σ-only Cox), B2 (P4 forecast + Monte-Carlo first-passage table), level 1 (Student-t steps)
- **Exit:** B2 calibration on development walk-forward reported

### Phase 6 — Interpretable models
- [ ] Cox PH (Schoenfeld check) and discrete-time hazard; walk-forward on development; select on validation
- **Exit:** decision rule §7.3 applied; all trials logged

### Phase 7 — Optional: RSF, DeepSurv, WTTE-RNN
- **Exit:** compared with level 2 on validation

### Phase 8 — Risk overlay (validation)
- **Exit:** R3 vs R1 reported with CIs

### Phase 9 — Tests and report
- [ ] Test A once; Test B once (≥ 2027-05-31); `REPORT.md`
- **Exit:** report written, positive or negative

---

## Session log

### 2026-10-23
- Feasibility review of the survival-analysis framing against the sibling data: dump target feasible, delisting not; σ alone gives C ≈ 0.65 for a 30% dump, so B2 is the real bar.
- Library choice: TA-Lib (tested against finta, ta and pandas-ta-classic on pandas 3.1 / numpy 2.5; finta rejected).
- Counts-only check on development: E1 (κ = 2, H = 20) 7.4% of landmarks (random walk 6.6%); κ = 2.5: 4.0% vs 1.8%.
- Wrote `PROJECT.md` (draft) and `PROBLEMATICS.md`.
- Phase 0 completed: package scaffolded, dependencies locked (pandas < 3 forced by lifelines 0.30.3), data copied and verified.
- Phase 1 completed: five modules + tests ported; `config/pipeline.yaml` added; rebuilt universe and the 15 ported features both reproduce the sibling's files exactly.
- Phase 2: events/evaluate/baselines/design written and tested; each outcome experiment (P1, P3, P4) run once at a committed state. P4's rule had no branch for "no option passes" — owner chose HAR + logistic recalibration. P5's first run crashed (IRLS memory); reworked to measure the fit alone and both solvers (compute only, no outcome). P6 downloaded 1,500 symbols from Alpaca (SIP). P7 found historical SIP quotes available on the free plan. Frozen config written; tag `spec-frozen` created and pushed to origin.
- Phase 3 completed: 7 new features added and tested (truncation on real series, sibling equality, scale invariance); `data/derived/features.parquet` built.
- Phase 4 completed: full mid-cap download (3,482 symbols), mid-cap set built including the panel's own mid-cap days (avoids dropping mid-caps that later collapsed), Kaplan-Meier tables + plots on development only. E1 is as frequent in mid-caps as in penny stocks; inverse σ gradient in both.
