# CLAUDE.md

Guidance for Claude Code (and any collaborator) working in this repository.

## Project status

**Phase 9: Test A done and `REPORT.md` written (2026-10-24); Test B pending (evaluate once on or after 2027-05-31); Phase 7 deferred (Google Colab notebook). Spec FROZEN at tag `spec-frozen`: `config/frozen.yaml`, `PROJECT.md` and the PROBLEMATICS decisions do not change.**

Research question: for a volatile US small cap ($0.50–$5) on a given day, what is the probability of a crash within the next 20 trading days, and does anything predict it better than a **volatility forecast plugged into a random walk** (baseline B2)? "Nothing beats B2" is an equally valid outcome.

This is a **separate project** from `C:\dev\PenyStock_prediction` (the sibling). Never import `penny_entry`; data is copied (`PROVENANCE.md`), code is ported (Phase 1).

Documents, in reading order:
- `PROGRESS.md`: handoff log. Current state, **Next step**, key decisions ("do not re-litigate"), roadmap, session log. Read it first; update it at the end of every session.
- `PROJECT.md`: specification (data, universe, events, features, models, validation, overlay, bias checklist).
- `PROBLEMATICS.md`: open design questions P1–P7, each settled by an experiment with a decision rule written before it runs.
- `REPORT.md`: results and conclusions (interim final; Test B pending).
- `FULL_REPORT.md`: the full study (objective, data, P1-P7, methodology, results with figures, discussion); figures in `results/report/` from `penny_hazard.report_figures`.
- `xgb/`: GPU discrete-time XGBoost extension (`APPROACHES.md` §9), its own uv project with its own `trials_log.csv`. Done through Test A (descriptive). Results, conclusion and an open TODO (Test B overlay pre-registration) are in `xgb/README.md`. Run its commands from inside `xgb/`.
- `APPROACHES.md`: Phase 7 methods and protocol (RSF, DeepSurv, WTTE-RNN), written before any Phase 7 fit. Phase deferred: to run later as a Google Colab notebook.
- `PROVENANCE.md` / `provenance.json`: copied data, sibling commit, SHA-256, row counts.
- `config/pipeline.yaml`: data/universe settings inherited unchanged from the sibling's `grid.yaml`; read by the ported modules. Never edit.

Work phase by phase. Do not start a phase before the previous one's exit criterion is met.

## Commands (uv only: never pip or manual venv activation)

```bash
uv sync                                          # build the env from uv.lock (committed)
uv run python -m penny_hazard.provenance verify  # checksums + row counts of copied data
uv run python -m penny_hazard.provenance copy    # (re)copy from ../PenyStock_prediction; refuses to overwrite without --force
uv run python -m penny_hazard.universe           # rebuild universe -> data/derived/, compare with the copy
uv run python -m penny_hazard.events             # landmarks + event counts -> data/derived/
uv run python -m penny_hazard.design pN          # design experiment N (needs a clean git tree; appends design_log.csv)
uv run python -m penny_hazard.midcap download    # mid-cap SIP bars (resumes) -> data/derived/midcap/raw/
uv run python -m penny_hazard.midcap build       # mid-cap universe + landmarks (and penny landmarks)
uv run python -m penny_hazard.km                 # Kaplan-Meier tables + plots, development only -> results/km/
uv run python -m penny_hazard.walkforward        # baselines, development walk-forward -> results/baselines/, trials_log.csv (clean tree)
uv run python -m penny_hazard.models ph-check     # Schoenfeld PH check (slow: ~2 h) -> results/models/
uv run python -m penny_hazard.models develop      # level 2 vs B2 on the development walk-forward (clean tree)
uv run python -m penny_hazard.models validate     # level 2 selection + decision rule on validation (RUN ONCE, done)
uv run python -m penny_hazard.overlay            # Phase 8 risk overlay on validation (RUN ONCE) -> results/overlay/
uv run python -m penny_hazard.holdout test-a      # Phase 9 Test A: survival + overlay (RUN ONCE) -> results/test_a/
# Phase 7 (deferred; to run later on Google Colab):
uv run python -m penny_hazard.phase7 compute-check # Phase 7 step 0: timing + placement (no outcome)
uv run python -m penny_hazard.phase7 tune         # Phase 7 tuning on the 2021-22 inner split (development)
uv run python -m penny_hazard.phase7 develop      # Phase 7 walk-forward vs B2 and level 2
uv run python -m penny_hazard.phase7 validate     # Phase 7 validation (RUN ONCE)
# Phase 7 deep learning (DeepSurv, WTTE-RNN; steps run on Colab with notebooks/phase7_deep_colab.ipynb):
uv run python -m penny_hazard.deep export        # local: 60-bar sequences for the bundle (once)
uv run python -m penny_hazard.deep probe         # then tune, develop, validate (each RUN ONCE, on the Colab GPU)
uv run python -m penny_hazard.deep import-trials # local: append results/deep/trials_log.csv to trials_log.csv (once)
uv run python -m penny_hazard.report_figures    # figures for FULL_REPORT.md from committed tables -> results/report/
uv run pytest                                    # all tests
uv run ruff check . && uv run ruff format .
uv run jupyter lab
uv add <pkg> / uv add --dev <pkg>
```

Two environments may exist:
- On Windows: the normal `.venv` in this folder (`uv sync`).
- When Claude works through the Linux shell on this machine: set `UV_PROJECT_ENVIRONMENT=$HOME/envs/penny_hazard` so that a Linux venv is **never** created inside this folder.

## Gotchas

- lifelines `predict_survival_function` on a **stratified** Cox returns columns grouped by stratum: reindex to the input rows.

- The Windows console is cp874: printed output must be ASCII (a `→` in a print crashes the script).
- **pandas is pinned < 3** because lifelines 0.30.3 requires it. The sibling ran pandas 3.1. Copied parquet files read fine, but strings load as `object`, not `str`. Watch for pandas-3-only idioms when porting code.
- `alpaca-py` 0.44 crashes parsing newer exchange codes (`TXSE`) in the assets endpoint; the sibling's `reference.py` calls the REST API directly.
- Ad-hoc scripts fed via stdin must call `load_dotenv(".env")` with an explicit path.
- TA-Lib ≥ 0.8 wheels bundle the C library; no separate install.

## Data rules

- `data/` is git-ignored. Files listed in `provenance.json` are **read-only inputs**: never modify them. Run `provenance verify` before any phase that reads them.
- All new outputs go to `data/derived/`.
- `daily_panel.parquet`: `open/high/low/close` are split-adjusted (returns, events, indicators); `close_raw` and `dollar_volume` are as-traded (price and liquidity filters only). Never apply a price threshold to the adjusted `close`.
- `series` (not `symbol`) is the unit: tickers are reused, and series are cut at gaps > 30 days and at discontinuities. Nothing rolls across a cut.
- `data/reference/sibling_features.parquet` is a cross-check for ported features, **never a model input**.

## Invariants (check every change against them)

- Alpaca requests always use `feed="sip"`; split-adjusted and raw downloads as in the sibling.
- Every feature at landmark t uses only data ≤ close of t (truncation test: features unchanged when data after t is deleted).
- Event peaks start **at t** (running max over t…t+k), never before t.
- No centred or backward-shifted indicators (e.g. DPO centred, Ichimoku chikou span).
- Splits are time-ordered: 2016–22 development, 2023–24 validation, Test A 2025-01-01 → 2026-10-21 (run once, already seen by the sibling), Test B = forward data from 2026-10-22 (run once, evaluated ≥ 2027-05-31). Never split randomly. Purge landmarks whose window crosses a boundary; embargo 20 bars.
- **Design experiments** (`PROBLEMATICS.md`) may use outcomes from development only, never fit a model with the 22 features, and are logged in `design_log.csv`. **Model trials** are logged in `trials_log.csv`.
- Nothing in `config/frozen.yaml` changes after `spec-frozen`.
- Interpretable models first (Cox, discrete-time hazard). Deep learning is a comparison only.
