# Handoff — Penny Stock Crash Hazard

> Progress log so a future session can resume without the original conversation.
> Specification: `PROJECT.md` · Design experiments: `PROBLEMATICS.md` · Copied data: `PROVENANCE.md`
> Last updated: 2026-12-26

## Current State

**What this is:** Survival-analysis study of crash timing in the sibling project's point-in-time universe of volatile US small caps. Core question: does anything beat a volatility-forecast random-walk baseline (B2)? "Done" = Phase 9 report written, positive or negative.

**▶ Next steps (in this order):**

1. **TODO, time-critical: pre-register the Test B overlay comparison for the XGBoost extension.** The comparison is R3 with the XGBoost E2 exclusion vs R3 with the level-2 E2 exclusion vs R1, under the §8.1 rules. Write it into `APPROACHES.md` (§9, as a dated amendment) and commit it **before any forward (Test B) data is downloaded**, or it is no longer a pre-registration. Details: `xgb/README.md`, *Conclusion and perspective*, item 1.
2. **Build the Test B forward-data step:**
   - SIP download with the ported `download.py`;
   - `quality.clean_panel`, universe and features into `data/derived/test_b/`, provenance with SHA-256;
   - wire `holdout.build_test_frames("test_b")`, which currently raises `NotImplementedError`;
   - add an `export-test-b` step to `xgb/` (a mirror of `export-test-a`).
   The landmark window is 2026-10-22 → 2027-04-30.
3. **Test B, once, on or after 2027-05-31.**
   - Main project: `holdout test-b` for survival and overlay (§7.4).
   - Extension: `xgb` test-b with the saved models (§9.5; Test B is its confirmatory test).
   - Then mark `REPORT.md` final.
4. **Optional, Phase 7 random forest:** branch `phase7-rsf-notebook`. Run the step 0b ExtraSurvivalTrees probe on a Colab **CPU High-RAM** runtime (`COMMIT = "833d667"`). Write the dated amendment (estimator, rows, trees) **before** tuning. See the Phase 7 block below.
5. **Housekeeping:** the GitHub repository is **public** (owner switched it for Colab on 2026-10-24 and plans to make it private again). When it is private again:
   - the forest notebook clones with the `GITHUB_TOKEN` Colab secret or its `repo.zip` fallback;
   - the XGBoost notebook clones **without** credentials, so it needs the same token step added first.

**Done & verified (Extension §9, GPU discrete-time XGBoost, 2026-10-24; merged into `main` at `1feac83`):**
- **Protocol:** `APPROACHES.md` §9 pre-registered before any fit (`3527d7b`). It was added after Phase 6, Phase 8 and Test A had been seen, so validation and Test A are **descriptive** for it, and Test B is its confirmatory test. Location amendment: the project lives in `xgb/`, its own uv project with `penny_hazard` as editable path dependency `..` and its own `xgb/trials_log.csv`.
- **Code** (`xgb/src/penny_xgb/`):
  - `model.py`: `DiscreteTimeXGB`. One row per landmark per day, the 22 features + k, `binary:logistic`, `hist`.
  - `data.py`: bundles checked by SHA-256.
  - `run.py`: probe → tune → develop → validate → export-test-a → test-a, each run once. Validate saves every model; `load_models()` reloads them on the right device.
  - `notebooks/xgb_colab.ipynb`: results and trial log kept on Drive.
  - 10 synthetic tests.
- **Runs:** probe to validate on a Colab Tesla T4 at `b53ac63`; Test A locally on the CPU at `9b07a32` with the saved models (trials 1–14).
  - **Tuning:** depth 3 wins (E1: min_child_weight 20, 190 rounds; E2: 100, 770 rounds).
  - **References reproduce the main project exactly:** 7e-14 vs Phase 6 validation, 1.1e-13 vs the main Test A.
- **Results (descriptive):** on validation **and** Test A, the only model that passes §7.3 vs B2 **and** beats the selected level-2 model for **both** events.
  - E1 Test A: −0.00117 vs B2, −0.00051 vs Cox, slope 0.82.
  - E2 Test A: −0.01325 vs B2, −0.00679 vs level 2, slope 0.94.
  - Uno's C about +0.02 over level 2.
- **Interpretation** (`xgb/README.md`, *Conclusion and perspective*):
  - The gain comes from low-order interactions.
  - E1 is barely predictable at all: Brier skill vs the base rate is 3.5–4.3%.
  - The E2 gain is worth the negligible training cost (minutes on a GPU) if Test B confirms it.
- **Saved models:** `xgb/models/` (git-ignored, about 210 MB, verified locally) and Drive `MyDrive/penny_xgb_models/`. Manifest in `xgb/results/models_manifest.json`.
  - GPU reload reproduces the saved predictions exactly; CPU reload differs only by float noise (≤ 1.4e-6, tolerance 1e-5).
  - Colab used Python 3.13, the local machine 3.12; reload works.

**Done & verified (Phase 9 part 1, 2026-10-24):**
- `holdout.py` (Test A split: from the 21st trading day of 2025 to 20 bars before the data end; run-once guard per part), `overlay.py` made period-generic with the secondary E2 decision; tests (170 pass). Code committed before the run (`ccc55ec`).
- **Test A, run once** (102,248 landmarks, 2025-02-03 → 2026-09-23; trials 45–68): E1 selected Cox Δ −0.00065 [−0.00127, +0.00005], slope 0.64 → **no**; E2 discrete-time hazard Δ −0.00645 [−0.01011, −0.00292], slope 1.09 → **yes** (replicates validation). Overlay primary (E1 exclusion) **does not work** (ΔCVaR −0.06 pt [−0.51, +0.36]); secondary (E2 exclusion, chosen after validation) **works** (ΔCVaR +3.01 pt [+2.40, +3.75], Δmean +0.42 pt [+0.15, +0.66]).
- `REPORT.md` written (interim final; Test B pending): E1 → H0 stands (volatility-scaled crash = volatility question); E2 → features add value, replicated once; overlay = risk reduction only (every book loses money). Caveats: Test A not clean (sibling), E2 gain vs *raw* B2 only ≈ −0.0013 on Test A, calibration level drift (E2 rate 24% → 28% → 37%), Test B power (SE ≈ 0.0007 E1, 0.0015–0.0036 E2).

**Owner decisions for Phase 9 (2026-10-23, before Test A; recorded in `PROJECT.md` §7.4):** (1) use the models **as fitted on development (2016–2022)** — no refit on development + validation; (2) **add the E2-based exclusion** (R3 with the Phase 6 E2 discrete-time hazard) vs R1 as a **secondary** pre-registered overlay comparison on Test A and Test B, labelled as chosen after seeing validation.

**Done & verified (Phase 8, 2026-10-23):**
- `overlay.py`: trades (entry at the t+1 open, exit at the close of bar t+20 or at the last close if the series ends), per-day weights (R0, R1 inverse σ̂ from B2, R2 / R3 drop the day's top decile of predicted risk), weighted CVaR, 20-sleeve daily book, paired month-block bootstrap; 8 tests. Protocol `PROJECT.md` §8.1 committed before the run (`d99843c`).
- **Run once on validation** (115,203 trades, 464 days; trials 37–44): **R3 (E1 Cox exclusion) vs R1 does not work** — ΔCVaR −0.08 pt [−0.56, +0.51], Δmean −0.07 pt. The same with B2's P(E1). Exit criterion met (R3 vs R1 reported with CIs).
- Findings: (1) the E1 high-risk decile is mostly calm stocks (inverse σ), so excluding it does not cut losses; (2) **descriptive lead:** excluding by the E2 model's P(30% drop) cuts tail risk clearly (vs R1: CVaR +2.7 pt [+2.2, +3.3], share of ≥ 30% losers −1.2 pt, mean +0.33 pt [+0.11, +0.51], max drawdown −3.1 pt); (3) inverse-volatility weighting alone is the largest effect (CVaR +2.6 pt vs equal weight); (4) every rule loses money over 2023–24 (equal-weight book −62%), as the sibling found — the overlay is judged on risk only. Refitted models reproduce the Phase 6 validation Brier exactly.

**Phase 7 — deferred, partly prepared (Colab notebook on branch `phase7-rsf-notebook`, not merged).** **No Phase 7 outcome has been seen.**
- **Protocol and code:** `APPROACHES.md` (binding since `bb78f0f`; amendments at the end); code and tests `410b92b` (`sequences.py`, `flex.py`, `phase7.py`).
- **Local step 0 (2026-10-23):** stopped after 35 min inside the first forest timing fit.
- **On the branch:**
  - `notebooks/phase7_rsf_colab.ipynb` (forest only), with private-repo fallbacks, a clean-failing setup, and saving and reload of all final models.
  - Input bundles exported at `4177a2c` (`results/flex/colab_inputs.json` on that branch; files in `data/derived/flex/bundle/` and on Drive `MyDrive/penny_hazard_flex/`).
  - `flex.RandomSurvivalForestModel(estimator="rsf"|"extra")`.
  - Step 0b probe (`833d667`): both estimators on the same runtime, a per-fit cap, and prediction timing.
- **First Colab probe** (GPU runtime with only **2 CPU cores**): fit time grows about quadratically with rows. One protocol fit (50k rows, 300 trees) is estimated at **0.8–4.3 h**; the whole forest run at up to about 100 h.
- **Next for Phase 7:**
  1. Run step 0b on a **CPU High-RAM** runtime.
  2. Choose the estimator, rows and trees from its table.
  3. Write the dated amendment before tuning.
  4. Then tune → develop → validate (once).

  Phase 7 never changes the H1 selection.

**In progress (Phase 7 deep learning, 2026-12-26; branch `phase7-deep-learning`):** DeepSurv and WTTE-RNN with PyTorch on a Colab GPU. **No outcome has been seen.**
- **Protocol:** `APPROACHES.md` §2–§5 unchanged, plus the 2026-12-26 amendment.
- **Code:** `deep.py` (runner), GPU fixes in `flex.py`, `tests/test_deep.py` (all steps on a synthetic bundle), `notebooks/phase7_deep_colab.ipynb`. Not yet run on a GPU.
- **Next:**
  1. ~~Export the sequences~~ done at `06b24d9` (`results/deep/inputs.json`); the notebook is pinned to `1f4fdd7`.
  2. Upload `seq_*` and `bundle_seq.json` from `data/derived/flex/bundle/` to `MyDrive/penny_hazard_flex/`.
  3. On Colab: probe → tune → develop → validate, each once.
  4. Copy `MyDrive/penny_deep_results/` into `results/deep/`, run `deep import-trials`, commit, and add the results to `REPORT.md`.

**Done & verified (Phase 6, 2026-10-23):**
- `models.py`: `Preprocessor` (ported: winsorize 1/99%, median impute + flags, standardize), `CoxFeatures` (lifelines, optional σ-tercile strata), `ph_test` (scaled Schoenfeld vs rank of time), `DiscreteHazard` (person-period, splines for k and 5 fixed features, chunked-Hessian SEs), runners `ph-check`, `develop`, `validate`. Protocol in `PROJECT.md` §6.1 committed before any outcome.
- PH check (`28b0031`, 114 min — the Schoenfeld test dominates): violated for E1 (13/22) and E2 (14/22) → stratified Cox.
- **Bug found and fixed:** lifelines returns *stratified* survival curves grouped by stratum, not in input order; the first development run (trials 13–16, `513518b`) assigned curves to the wrong landmarks (C ≈ 0.5). Fixed in `a127b40` with a regression test; development re-run (trials 17–20, `34fd9f8`). Invalid rows kept in the log. Validation was run only after the fix.
- Development: no candidate's CI vs B2 excludes 0.
- **Validation (run once, trials 21–36, `34fd9f8`):** E1 (primary) selected = stratified Cox, Δ −0.00089 [−0.00164, −0.00014] but slope 0.75 → **does not add value under §7.3**; the discrete-time hazard would have passed (slope 0.84) but was not the selected candidate. E2 selected = discrete-time hazard, Δ −0.00389 [−0.00548, −0.00252], slope 0.97 → **adds value**. Full table in `PROJECT.md` §6. Exit criterion met.
- Findings: (1) relative volume (`log_rvol`) is the strongest term in every level-2 fit; (2) σ stays inverse for E1; (3) B2 recalibrated has slope 0.56 on validation for E1 (calibration drifts between periods); (4) gains are about 1% (E1) and 2% (E2) of the Brier score — near the limit Test B can resolve.

**Done & verified (Phase 5, 2026-10-23):**
- `baselines.py`: B0 (KM), B1 (Cox on log σ, lifelines), B2 = HAR → random-walk table → per-k logistic recalibration (IPCW weights, monotone in k), raw B2, level 1 = Student-t steps (ν fitted per fold on `ret_1_z`, about 3.0–3.2), raw and recalibrated. `evaluate.py`: + cumulative/dynamic AUC (= scikit-survival) and per-row Brier terms. `walkforward.py`: folds 2018–2022, pooled metrics with each fold's G, month-block bootstrap of differences vs B2, paired design effect, reliability plots, `trials_log.csv`. On synthetic random walks both B2 versions are calibrated (slope about 1).
- **Exit criterion met (B2 calibration on development walk-forward):** E1 slope 0.99, intercept 0.17, mean predicted 8.7% vs observed 10.3%; E2 slope 1.10, predicted 17.3% vs 24.4% (`results/baselines/`, table in PROJECT.md §6). Trials 1–12 logged (commit `d94e652`).
- Findings: (1) **Level 1 (Student-t steps, recalibrated) beats B2** on both events (E1 Δ −0.00069 [−0.00108, −0.00025]) but its E1 slope is 1.42 (fails the [0.8, 1.2] band): fat tails matter, probabilities too flat. (2) B1 (σ only) is close to B2 for E1; σ ranks E1 inversely (Cox coefficient −0.52 to −0.80). (3) The recalibration slope on logit p is small (b about 0.08–0.18 for E1): the random-walk probability is a weak, over-dispersed ranker that needs heavy shrinkage. (4) For E2, raw B2 has a lower Brier than recalibrated B2 (−0.0041, CI includes 0): recalibration fitted on earlier, calmer years pulls the level down while E2's rate rose in 2020–22, a level drift every fitted model will share. (5) Paired design effect 60–150 (E1): Test B can only resolve Brier differences of roughly 0.0015–0.005.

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
- **TODO before any Test B data:** the Test B overlay pre-registration for the XGBoost extension (Next steps, item 1).
- **Test B power is limited.** The 6-month standard error of the paired Brier difference is about 0.0007 (E1) and 0.0015–0.0036 (E2). The E1 gains (main level 2, and XGBoost vs level 2) are about one SE, so Test B can probably resolve only the E2 effects and XGBoost vs B2.
- **Calibration level drift.** The E2 event rate went 24% (development) → 28% (validation) → 37% (Test A), and every model fitted on 2016–2022 under-predicts it. Any level-update rule for future periods must be pre-registered before it is used.
- **1,000 bootstrap replicates** for final CIs; design experiments used 200. This was a new frozen choice, not in the draft spec.
- **pandas < 3**, forced by lifelines. Alternative if needed: scikit-survival + statsmodels `PHReg`. Not decided.
- `download.py` and `quality.clean_panel` have run end to end (mid-cap download, Phase 4). Test B will reuse them with its own output folder.
- **Python versions:** Colab runs Python 3.13, locally 3.12 is pinned. Saved models load across both, with a warning.

**Key decisions (do not re-litigate):**
- Separate project. Data copied with checksums, code ported, never import `penny_entry`.
- Copied: daily_panel, universe, calendar, quality_report, IWM, Alpaca assets, sibling features (cross-check only). Not copied: raw daily/hourly bars and entry-specific outputs.
- Landmark design: every universe member-day with ≥ 80 prior bars; follow-up H bars (draft H = 20).
- Delisting is censoring, not an event. FMP ruled out; SEC EDGAR only as a later extension.
- TA-Lib for indicators. Features: 15 ported + ADX, MFI, Bollinger width, MACD histogram / ATR + 3 volatility-dynamics features. RSI, ATR/close, distance to SMA 50, %B and stochastic were left out as redundant (R² 0.75–0.90 vs existing features).
- B2 (volatility forecast + driftless random walk) is the bar to beat. Decision rule in `PROJECT.md` §7.3.
- Design questions are settled only by `PROBLEMATICS.md` experiments with rules written first.

**Where things live:**
- **Docs:**
  - spec `PROJECT.md` · problems `PROBLEMATICS.md` · Phase 7 + extension protocols `APPROACHES.md` · results `REPORT.md`;
  - data record `provenance.json` · inherited pipeline config `config/pipeline.yaml` · frozen config `config/frozen.yaml`;
  - design runs `design_log.csv` + `results/design/` · model trials `trials_log.csv` (trials 1–68; 13–16 invalid).
- **Branches:**
  - `main`: everything below, including `xgb/` since `1feac83`.
  - `phase7-rsf-notebook`: forest notebook, ExtraSurvivalTrees option and probe, `results/flex/colab_inputs.json`; not merged.
  - `PennyStock_survival_xgb`: merged; kept as the record of the extension's development.
- **Extension `xgb/`:** own uv project (run commands from inside `xgb/`), own `xgb/trials_log.csv` (trials 1–14), results in `xgb/results/`, write-up in `xgb/README.md`, saved models in `xgb/models/` (git-ignored).
- **Derived outputs** (git-ignored, reproducible):
  - `data/derived/universe.parquet`, `features.parquet` (22 features), `landmarks_h20.parquet`, `event_counts.csv`;
  - `midcap_sample/n1500/` (P6 download), `midcap/` (raw downloads, cleaned download panel, mid-cap universe, mid-cap and penny landmarks with E1/E2/E2b/E3);
  - **`flex/bundle/`**: `dev_E1/E2`, `val_E1/E2` + `bundle.json` (exported at `4177a2c`); `test_a_E1/E2` + `bundle_test_a.json` (exported at `255b76b`).
- **Committed results:**
  - `results/design/` (P1–P7), `results/km/` (Phase 4);
  - `results/baselines/` (Phase 5: `wf_summary.csv`, `wf_by_year.csv`, `wf_fits.csv`, `reliability.csv`, reliability plots);
  - `results/models/` (Phase 6: `ph_check.*`, `develop_summary.csv`, `validation_summary.csv`, `validation_coefficients.csv`);
  - `results/overlay/` (Phase 8: summary, differences, decision, daily book + plot);
  - `results/test_a/` (Phase 9: survival + overlay);
  - `xgb/results/` (extension), `REPORT.md`, `trials_log.csv`.
- **Google Drive (owner's account):**
  - `MyDrive/penny_hazard_flex/`: input bundles. `dev_*` + `bundle.json` are uploaded; `val_*` were uploaded for the XGBoost validate step.
  - `MyDrive/penny_xgb_results/`: the extension's results and trial log, as written on Colab.
  - `MyDrive/penny_xgb_models/`: the extension's saved models.
- **Verify state:**
  - `git log --oneline`, `uv run pytest` (170 tests), `uv run python -m penny_hazard.provenance verify`;
  - in `xgb/`: `uv run pytest` (10 tests).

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

### Phase 5 — Baselines ✅
- [x] B0 (KM), B1 (σ-only Cox), B2 (P4 forecast + Monte-Carlo first-passage table), level 1 (Student-t steps)
- **Exit:** B2 calibration on development walk-forward reported ✅ (E1 slope 0.99)

### Phase 6 — Interpretable models ✅
- [x] Cox PH (Schoenfeld check) and discrete-time hazard; walk-forward on development; select on validation
- **Exit:** decision rule §7.3 applied; all trials logged ✅ (E1: no; E2: yes)

### Phase 7 — Optional: RSF, DeepSurv, WTTE-RNN ⏸ deferred (perspective)
- [x] Protocol `APPROACHES.md` + code and tests (`410b92b`)
- [x] Colab forest notebook + ExtraSurvivalTrees option and probe (branch `phase7-rsf-notebook`, `833d667`)
- [ ] Step 0b probe on a CPU runtime → dated amendment → tune → develop → validate (once)
- [ ] DeepSurv / WTTE-RNN on a Colab GPU (runner, tests and notebook ready on `phase7-deep-learning`; not yet run)
- **Exit:** compared with level 2 on validation

### Phase 8 — Risk overlay (validation) ✅
- [x] Protocol `PROJECT.md` §8.1, `overlay.py` + tests, run once on validation (`d99843c`)
- **Exit:** R3 vs R1 reported with CIs ✅ (does not work; E2-based exclusion is a descriptive lead)

### Phase 9 — Tests and report (Test B pending)
- [x] Protocol `PROJECT.md` §7.4 (`02f3737`), Test A runner + tests (`ccc55ec`)
- [x] Test A once (trials 45–68)
- [x] `REPORT.md` (interim final)
- [ ] **TODO first:** pre-register the Test B overlay comparison for the extension (before any Test B data)
- [ ] Test B: forward-data step, then run once on or after 2027-05-31 (main + extension); finalize `REPORT.md`
- **Exit:** report written, positive or negative ✅ (interim; final after Test B)

### Extension §9 — GPU discrete-time XGBoost (`xgb/`) ✅ through Test A
- [x] Protocol `APPROACHES.md` §9 (`3527d7b`) + location amendment; code, notebook, tests
- [x] Probe → tune → develop → validate on a Colab T4 (`b53ac63`); models saved and reload-checked
- [x] Test A, descriptive (`9b07a32`); conclusion in `xgb/README.md`; merged into `main` (`1feac83`)
- [ ] Test B overlay pre-registration (TODO) · Test B run (confirmatory)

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
- Phase 5 completed: six baselines × two events on the development walk-forward, run once at commit `d94e652` (trials 1–12). B2 recalibrated is calibrated in slope (0.99, E1); level 1 (Student-t) beats it in Brier but fails the slope band; paired design effect 60–150.
- Phase 6 completed: PH violated for both events → σ-stratified Cox; row-order bug in stratified Cox predictions found on development and fixed (invalid trials 13–16 kept); validation run once: E1 (primary) does not add value (selected Cox fails the slope band, 0.75), E2 adds value (discrete-time hazard, Δ −0.0039, slope 0.97). Trials 13–36.
- Phase 7: `APPROACHES.md` written and committed before any code (`bb78f0f`, pushed); code + tests (`410b92b`, 161 tests). Step 0 stopped after 35 min inside the first RSF timing fit; owner deferred Phase 7 to a later Google Colab notebook. Next: Phase 8.
- Phase 8 completed: protocol §8.1 committed first; overlay run once on validation (trials 37–44). Pre-registered R3 (E1 Cox exclusion) vs R1: no effect (ΔCVaR −0.08 pt, CI includes 0; Δmean < 0). Descriptive: E2-model exclusion cuts tail risk (CVaR +2.7 pt). Next: Phase 9 (decisions before Test A).

### 2026-10-24
- Phase 9: owner decisions recorded before Test A (no refit; secondary E2 overlay comparison), protocol §7.4 pushed (`02f3737`). Test A code committed (`ccc55ec`), Test A run once (trials 45–68): E1 no, E2 yes (replicated); overlay primary no, secondary yes. `REPORT.md` written (interim). Next: Test B (≥ 2027-05-31).
- Phase 7 notebook branch `phase7-rsf-notebook`: Colab RSF notebook. The step 0 probe on a 2-core GPU runtime put one protocol fit at 0.8–4.3 h; ExtraSurvivalTrees option and probe added (`833d667`), **not yet run** on a CPU runtime.
- **Extension §9, GPU discrete-time XGBoost (`xgb/`, merged into `main`):** protocol pre-registered (`3527d7b`).
  - Probe, tune, develop and validate ran on a Colab T4 at `b53ac63`; Test A ran locally with the saved models (trials 1–14 in `xgb/trials_log.csv`).
  - **Descriptive results:** on validation and on Test A, the only model that passes §7.3 vs B2 **and** beats level 2 for **both** events. E1 Test A: −0.00117 vs B2, −0.00051 vs Cox, slope 0.82. E2 Test A: −0.01325 vs B2, −0.00679 vs level 2, slope 0.94.
  - Test B is its confirmatory test. Models are saved in `xgb/models/` (git-ignored) and on Drive.
  - **TODO (before any Test B data):** pre-register the Test B overlay comparison (`xgb/README.md`, Conclusion and perspective).
- Extension Test A step added and run (`9b07a32` → `d803464`); models also saved locally in `xgb/models/` and verified. "Conclusion and perspective" written in `xgb/README.md`; the Test B overlay pre-registration is left as an open TODO. Branch merged into `main` (`1feac83`) and pushed. `PROGRESS.md` updated for the handoff.
