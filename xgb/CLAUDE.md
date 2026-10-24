# CLAUDE.md

Extension of `PennyStock_survival`, kept as its own uv project in `xgb/` on the branch `PennyStock_survival_xgb`: discrete-time crash hazard with gradient-boosted trees on GPU (XGBoost). Read `README.md` first. Run every command from inside `xgb/`.

## Rules

- **Protocol:** `../APPROACHES.md` §9 is binding (committed before any fit). Any change is a dated amendment there, committed **before** the step it affects.
- **uv only** (`uv sync`, `uv run ...`, `uv add ...`); never pip into a manual venv. On Colab, run steps through `uv run` from a shell.
- **Each step runs once** (`probe`, `tune`, `develop`, `validate`, `export-test-a`, `test-a`). Test A is descriptive only (§9.5); Test B is the confirmatory test. The checkout must be clean, and each trial records the commit. Validation bundles are uploaded only for `validate`.
- **Data:** only the main project's exported bundles (SHA-256 checked). Never copy the raw data here, and never modify the main project's files or its `trials_log.csv` from this project.
- **Models:** `validate` saves every final model with a manifest; reuse them with `run.load_models()` instead of refitting.
- **Console output must be ASCII** on the Windows machine (cp874 console).
- Commit and push only when the owner asks.

## Commands

```bash
uv run pytest                                       # synthetic tests (CPU)
uv run ruff check . && uv run ruff format .
uv run python -m penny_xgb.run probe --device cuda  # then tune / develop / validate
uv run python -m penny_xgb.run export-test-a         # local only: Test A frames (main project's split)
uv run python -m penny_xgb.run test-a --device cpu   # saved models on Test A, descriptive (RUN ONCE)
```
