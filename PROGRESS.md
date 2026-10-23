# Handoff — Penny Stock Crash Hazard

> Progress log so a future session can resume without the original conversation.
> Specification: `PROJECT.md` · Design experiments: `PROBLEMATICS.md` · Copied data: `PROVENANCE.md`
> Last updated: 2026-10-23

## Current State

**What this is:** Survival-analysis study of crash timing in the sibling project's point-in-time universe of volatile US small caps. Core question: does anything beat a volatility-forecast random-walk baseline (B2)? "Done" = Phase 9 report written, positive or negative.

**▶ Next step:** Phase 2. Write `events.py` test-first (synthetic paths: crash on first bar, crash on last bar, no crash, series ends inside window, peak after t), then event counts per period, then experiments P1 → P7 from `PROBLEMATICS.md` logged in `design_log.csv`.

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
- Design questions P1–P7: `PROBLEMATICS.md` (to settle in Phase 2).
- pandas < 3 (lifelines constraint). It did not hurt porting (Phase 1). Alternative if needed later: drop lifelines and use scikit-survival + statsmodels `PHReg`. Not decided.
- `quality.py` and `download.py` are ported and unit-tested but not run end to end here (the raw bars stay in the sibling). Their first real run is on new data: forward test / mid-cap set (Phase 4). That run will also need an output location per data set, so new data does not mix with the copied panel.

**Key decisions (do not re-litigate):**
- Separate project. Data copied with checksums, code ported, never import `penny_entry`.
- Copied: daily_panel, universe, calendar, quality_report, IWM, Alpaca assets, sibling features (cross-check only). Not copied: raw daily/hourly bars and entry-specific outputs.
- Landmark design: every universe member-day with ≥ 80 prior bars; follow-up H bars (draft H = 20).
- Delisting is censoring, not an event. FMP ruled out; SEC EDGAR only as a later extension.
- TA-Lib for indicators. Features: 15 ported + ADX, MFI, Bollinger width, MACD histogram / ATR + 3 volatility-dynamics features. RSI, ATR/close, distance to SMA 50, %B and stochastic were left out as redundant (R² 0.75–0.90 vs existing features).
- B2 (volatility forecast + driftless random walk) is the bar to beat. Decision rule in `PROJECT.md` §7.3.
- Design questions are settled only by `PROBLEMATICS.md` experiments with rules written first.

**Where things live:**
- Spec `PROJECT.md` · problems `PROBLEMATICS.md` · data record `provenance.json` · inherited pipeline config `config/pipeline.yaml` · frozen config `config/frozen.yaml` (Phase 2) · logs `design_log.csv`, `trials_log.csv` (created at first run).
- Derived outputs (git-ignored, reproducible): `data/derived/universe.parquet`, `data/derived/features_ported.parquet`.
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

### Phase 2 — Events and design decisions
- [ ] `events.py` test-first (synthetic paths: crash on first bar, crash on last bar, no crash, series ends inside window, peak after t)
- [ ] Event counts per period
- [ ] Experiments P1 → P2 → P3 → P4 → P5, then P6, P7 (`PROBLEMATICS.md`), logged in `design_log.csv`
- [ ] Write `config/frozen.yaml`; update `PROJECT.md`; tag `spec-frozen`
- **Exit:** every experiment has a decision; tag pushed

### Phase 3 — Features
- [ ] `features.py`: 15 ported + 4 TA-Lib + 3 volatility dynamics, computed per series on full history
- **Exit:** truncation test passes; ported features equal `sibling_features.parquet`

### Phase 4 — Descriptive Kaplan-Meier
- [ ] Download the mid-cap reference set (P6 thresholds)
- [ ] KM: penny vs mid-cap, by year, by σ quintile
- **Exit:** plots + table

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
