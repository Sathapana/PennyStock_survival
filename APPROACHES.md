# Approaches — Phase 7: flexible models (RSF, DeepSurv, WTTE-RNN) and extensions

> Methods and protocol for Phase 7, **written before any Phase 7 model is fitted** and committed before the first outcome run.
> Specification: `PROJECT.md` §6 (levels 3–4) · Level 2 protocol: `PROJECT.md` §6.1 · Decision rule: `PROJECT.md` §7.3
> Status: **binding; phase deferred** (2026-10-23, see Amendments) — committed 2026-10-23, before any Phase 7 code was written or any Phase 7 model fitted. Changes after this commit are listed below with their date and reason, and only before the step they affect.
> Last updated: 2026-12-26

---

## 1. Purpose and status of this phase

Phase 7 is a **comparison**, not a new attempt at H1. Level 2 (Phase 6) asked whether an interpretable model on the 22 features beats the volatility baseline B2; Phase 7 asks three narrower questions:

| Model | Question | What a "yes" would mean |
|---|---|---|
| **Random survival forest (RSF)** — level 3 | Do non-linearities and interactions among the 22 features add to level 2? | Level 2's linear-plus-splines form leaves signal on the table |
| **DeepSurv** — level 4 | Does a flexible (neural) risk score on the same 22 features add to level 2? | Same as RSF, with a smooth function class instead of trees |
| **WTTE-RNN** — level 4 | Do the raw last 60 daily bars contain crash information that the 22 hand-made features miss? | The feature set, not the model form, is the bottleneck |

Fixed consequences (not re-opened by anything in this phase):

- The **H1 selection is closed.** The models carried to Test A / Test B (Phase 9) are the level-2 models selected on validation in Phase 6 (E1: σ-stratified Cox; E2: discrete-time hazard). No Phase 7 result replaces them.
- Validation (2023–2024) **has already been used** for model selection. Phase 7 evaluates on it again (the Phase 7 exit criterion is a comparison on validation), so every Phase 7 validation number is a **second look** at the same data: descriptive, and reported as such. Each Phase 7 model is evaluated on validation **once**.
- Per `PROJECT.md` §6: a level-4 model "must beat level 2 on validation to be discussed". §2.5 defines "beats".

---

## 2. Common protocol (all three models)

### 2.1 Data, targets, splits

- **Landmarks, events, censoring:** exactly as in Phases 5–6 (`walkforward.build_frames`): universe member-days with ≥ 80 prior bars, H = 20, low-based events, **E1 (κ = 2, primary)** and **E2 (30 %, secondary)**, censoring at min(H, n_follow), survivors through H are survivors at H.
- **Inputs:** RSF and DeepSurv use the **22 frozen features** through the same `Preprocessor` as level 2 (training-set winsorizing at 1 / 99 %, median imputation with missing flags, standardization). WTTE-RNN uses bar sequences (§3.3). No feature is added, dropped or engineered per model.
- **Splits:** the frozen ones. Development 2016–2022 (walk-forward folds 2018–2022, as in Phases 5–6), validation 2023–2024 from the 21st trading day of 2023 (20-bar embargo), purge of windows that cross a boundary.
- **Prediction contract:** every model returns F(k | x) = 1 − S(k | x) for k = 1…20, one row per input landmark **in input row order**, non-decreasing in k. This is the interface `walkforward.walk_forward` already consumes, so the metrics, bootstrap and logging code of Phases 5–6 are reused unchanged.
- **No recalibration** of any Phase 7 model, as for level 2: the probabilities are evaluated raw. (B2 keeps its logistic recalibration — that is the baseline's definition, P4.)

### 2.2 Hyperparameters: tuned on development only

Each model has a small grid fixed in §3. It is tuned **once per event**, on one inner time split of development:

- **Tune-train:** development landmarks whose 20-bar window ends before 2021-01-01.
- **Tune-test:** landmarks with the window inside 2021-01-01 → 2022-12-31, dated from the 21st trading day of 2021 (20-bar embargo).
- **Selection criterion:** the lowest IPCW Brier score at k = 20 on tune-test (the primary metric). Ties within 1e-5: the simpler configuration (listed first in §3).
- For neural networks the **number of epochs** is part of the tuning: training stops when the tune-test loss has not improved for the stated patience, and the best epoch count is recorded. Later fits (walk-forward, validation) train for that **fixed** number of epochs on their full training set, with no early stopping on any test data.

Caveat, stated up front: tune-test overlaps the 2021 and 2022 walk-forward folds, so the development walk-forward (§5, step 3) is slightly optimistic for Phase 7 models. It is reported, never used to select.

### 2.3 Randomness

- Fixed seeds, recorded in the trials log. RSF: one seed (300 trees average out the randomness).
- Neural networks: tuning uses a single seed (0). Every later fit is a **3-seed ensemble** (seeds 0, 1, 2), with the survival curves averaged. The ensemble — not any single seed — is the model.

### 2.4 Comparisons and metrics

All metrics as in `PROJECT.md` §7.2: IPCW Brier at k = 20 (primary), integrated Brier score, Uno's C at τ = 20, cumulative/dynamic AUC at k = 5 and 20, IPCW calibration slope and intercept, with 95 % calendar-month block bootstrap CIs (1,000 replicates, same block definition and seed as Phase 6).

Two paired comparisons per model and event:

1. **vs B2 (recalibrated):** the §7.3 rule applied and reported, for continuity with Phases 5–6.
2. **vs level 2:** against the **selected** level-2 model for that event (E1: stratified Cox; E2: discrete-time hazard). The other level-2 candidate is shown alongside, descriptively.

### 2.5 "Beats level 2" (fixed now)

A Phase 7 model beats level 2 for an event if, on validation, **both** hold:

- its Brier-at-20 difference vs the selected level-2 model has a 95 % month-block CI **entirely below 0**, and
- its calibration slope lies in **[0.8, 1.2]**.

This mirrors §7.3 with level 2 in place of B2. Three models × two events = six comparisons on data already used once: a single "yes" is weak evidence and is reported with that multiplicity stated. A "yes" means the model is **discussed** in `REPORT.md` (what it captures that level 2 does not); it does **not** enter the confirmatory Test A / Test B comparison (§1).

### 2.6 Logging and run discipline (unchanged from Phases 5–6)

- Code, tests and this document are committed **before** any step that sees an outcome; every outcome run needs a clean git tree; the commit hash goes into the log.
- Every fit that is evaluated (tuning configurations included) is a trial in `trials_log.csv` with `phase = 7` and the configuration in the `setting` column. Tuning trials are logged with `period = tune_2021_2022`.
- An invalid run (for example a bug found afterwards) stays in the log, flagged, as was done with trials 13–16.

---

## 3. The three models

### 3.1 Random survival forest (level 3)

**Method.** An ensemble of survival trees (Ishwaran et al., 2008). Each tree is grown on a bootstrap sample; at every node a random subset of features is tried and the split maximizing the **log-rank statistic** between the two children is kept. Each leaf stores a Kaplan-Meier / Nelson-Aalen estimate from its training landmarks; a new landmark's survival curve is the average of its leaves' estimates across trees. No proportional-hazards assumption, interactions found automatically — which is what this check is for.

**Implementation.** `sksurv.ensemble.RandomSurvivalForest` (scikit-survival 0.28, already a dependency), `n_jobs = 8`. Discrete times 1…20; the forest's step functions are evaluated at k = 1…20.

**Training size.** Fixed by `PROJECT.md` §6: **a uniform random subsample of ≤ 50,000 training landmarks** (seeded; same draw for E1 and E2). Level 2 trained on all landmarks (about 341k on full development), so the RSF works with about 15 % of the data — a handicap stated in the results. Trees use the preprocessed features (scaling is irrelevant to trees but the imputation and missing flags are shared with level 2).

**Grid (6 configurations; `n_estimators = 300` fixed):**

| min_samples_leaf | max_features |
|---|---|
| 50, 200, 800 | `"sqrt"` (4 of the 24 columns: 22 features + 2 missing flags), 0.5 |

Order for tie-breaking: larger leaves and `"sqrt"` first (simpler).

**Interpretation output.** Permutation importance (drop in tune-test Brier at k = 20 when a feature is shuffled) on the tune split only — descriptive, development data.

### 3.2 DeepSurv (level 4)

**Method.** Cox model with the linear score replaced by a neural network g_θ (Katzman et al., 2018):

  h(k | x) = h₀,s(k) · exp(g_θ(x)),

fitted by maximizing the Cox partial likelihood; the baseline hazard h₀ is then estimated by the Breslow estimator using the fitted scores, and S(k | x) = S₀,s(k)^exp(g_θ(x)).

Two adaptations, both forced by Phase 6 results or by this data, and decided here before any outcome:

1. **Stratified by σ tercile.** The Phase 6 Schoenfeld check rejected proportional hazards for both events, and the §6.1 rule stratified the Cox candidate by σ tercile. DeepSurv keeps the same proportional-hazards structure in g_θ, so the **same rule applies**: risk sets and baseline hazards are computed within σ terciles (edges from the training set, as in `CoxFeatures`); σ stays an input of g_θ.
2. **Efron ties.** Time is discrete (20 bars) and ties are massive (thousands of events per bar). The partial likelihood uses **Efron's** tie correction, as lifelines did for level 2; Breslow's approximation is biased under heavy ties.

**Implementation: own PyTorch code, not pycox.** `PROJECT.md` names pycox; this is changed here, before any fit, for three reasons: pycox has no stratified Cox loss, uses Breslow ties, and its last release (2021) predates numpy 2 and the locked environment. The loss is about 40 lines and is **verified against lifelines**: with no hidden layer (g_θ linear), the fitted coefficients must match `CoxPHFitter` (Efron, with and without strata) on synthetic data (§4). New dependency: `torch` (CPU wheel).

**Training.** Full-batch (the partial likelihood is not separable over mini-batches, and 341k × 24 inputs fit in memory): Adam, learning rate 1e-3, weight decay 1e-4, up to 1,000 steps, patience 50 steps on the tune-test negative partial log-likelihood.

**Grid (8 configurations):**

| Hidden layers | Width | Dropout |
|---|---|---|
| 1, 2 | 32, 64 | 0.1, 0.3 |

ReLU activations, batch normalization after each hidden layer. Order for tie-breaking: 1 layer, width 32, dropout 0.3 first.

### 3.3 WTTE-RNN (level 4)

**Method.** A recurrent network reads the bars before the landmark and outputs the two parameters of a **Weibull** time-to-event distribution (Martinsson, 2016):

  S(k | x) = exp(−(k / α)^β),  α > 0 (scale), β > 0 (shape).

Because events are counted on whole bars, the **discrete** Weibull likelihood is used. For a landmark with time T and event indicator d:

- event in bar T (d = 1): log P(T) = log[ S(T − 1) − S(T) ],
- censored or survivor at T (d = 0): log S(T).

The loss is the negative mean log-likelihood. Following Martinsson: α = exp(a)·α₀ with α₀ initialized from the training mean of T, β = softplus(b) bounded to [0.05, 5] for numerical stability.

Known limitation, accepted: a Weibull hazard is **monotone** in k. If the true hazard over the 20 bars rises then falls, the model cannot represent it. This is part of the method as specified, not something to tune.

**Input sequence (fixed now).** The last **60 bars** up to and including t, of the landmark's own series (never across a series cut; the ≥ 80-prior-bars landmark rule guarantees 61 bars are available). Split-adjusted prices; σ_t is the universe σ at t (60-day, data ≤ t). Six channels per bar j:

| Channel | Definition | Clip |
|---|---|---|
| Return | log(close_j / close_{j−1}) / σ_t | ±10 |
| Range | log(high_j / low_j) / σ_t | [0, 10] |
| Close location | (2·close_j − high_j − low_j) / (high_j − low_j), 0 if high = low | [−1, 1] |
| Gap | log(open_j / close_{j−1}) / σ_t | ±10 |
| Dollar volume | log(dollar_volume_j / median dollar volume of the 60 bars) (as-traded) | ±5 |
| Market | IWM log return on date_j / IWM's 60-bar σ at t (0 if IWM has no bar that day) | ±10 |

Static input, concatenated to the final hidden state: log σ_t (standardized with training mean and standard deviation), so that the volatility *level* — removed from the channels by the scaling — is still available.

The **22 features are deliberately not given** to WTTE-RNN: the question is whether raw sequences carry information the features miss (§1). A model that also received the features would answer a different question.

**Architecture.** One LSTM layer → hidden state ⊕ log σ_t → dropout 0.2 → linear layer → (a, b). Mini-batches of 1,024 landmarks, Adam 1e-3, gradient-norm clipping at 1.0, up to 40 epochs, patience 5 epochs on the tune-test loss.

**Grid (3 configurations):** LSTM hidden size 16, 32, 64 (16 first for tie-breaking).

**Truncation test (required before any fit).** As for the features (Phase 3): deleting all data after t leaves the landmark's input tensor unchanged, on synthetic data and on 25 random real series cut at a random member-day.

---

## 4. Tests written before any outcome run (synthetic data only)

| Test | Checks |
|---|---|
| Row order | Every model's `predict` on a frame with a non-default index returns rows in input order (single-row predictions equal batch predictions) — the Phase 6 bug class |
| Monotone output | F(k) non-decreasing in k, values in [0, 1], shape (n, 20) |
| RSF recovers structure | On data with a hazard driven by an interaction x₁·x₂, RSF's tune-test Brier beats a linear Cox's |
| DeepSurv = Cox when linear | No hidden layer: coefficients match lifelines `CoxPHFitter` (Efron) within 1e-3, unstratified and σ-stratified; Breslow baseline matches lifelines' baseline survival |
| DeepSurv non-linear | Recovers a hazard driven by x₁² (better Brier than linear) |
| Weibull likelihood | Loss equals a hand computation for event and censored cases; probabilities over k = 1…∞ sum to 1 |
| WTTE recovers parameters | On sequences whose last return sets α and β, fitted α̂, β̂ track the truth |
| Sequence builder | Truncation test (§3.3); no window crosses a series cut; channels match hand computation on a toy series |
| Reproducibility | Same seed → identical predictions |
| Checkpoint resume | A neural fit interrupted after epoch e and resumed from its checkpoint gives the same predictions as an uninterrupted fit (CPU) |

---

## 5. Run order (each step once, at a clean committed state)

0. **Compute check** (no outcome; like P5). Time one tune-train fit per model and event, extrapolate the cost of every later step. The placement and skip rules are in §6.3. The estimates and the decisions are logged in `results/flex/compute_check.json` and committed before step 1.
1. **Tune** (development only): grids of §3 on the inner split of §2.2, per event. Writes `results/flex/tuning.csv`; the chosen configuration per model × event is frozen in `results/flex/chosen.json` and committed before step 2.
2. *(commit)*
3. **Development walk-forward** (folds 2018–2022, chosen configurations): reported next to B2 and level 2, nothing selected. `results/flex/develop_summary.csv`.
4. **Validation, once:** each model fitted on all development landmarks (RSF: a 50k subsample), evaluated on validation; comparisons vs B2 (§7.3) and vs level 2 (§2.5). `results/flex/validation_summary.csv`, reliability plots, and the `PROJECT.md` §6 results row.

Expected cost and where each step runs: §6.

**Exit criterion (Phase 7, `PROGRESS.md`):** all three models compared with level 2 on validation, §2.5 applied, all trials logged.

---

## 6. Compute environment

### 6.1 Machines

| Machine | Hardware | Role |
|---|---|---|
| **Local** (default) | 8 CPU cores, 16.7 GB RAM, no GPU, Windows | Everything, unless §6.3 moves WTTE-RNN out |
| **Google Colab** (fallback) | One NVIDIA GPU (T4 class), about 12 GB RAM, 2 vCPUs, sessions capped at about 12 h, GPU not guaranteed on the free tier | WTTE-RNN fits only, if §6.3 says so |

The Colab CPU runtime is never used: it has fewer cores than the local machine.

### 6.2 Expected cost (estimates; step 0 replaces them with measurements)

| Model | Local | Colab GPU | Default placement |
|---|---|---|---|
| RSF | Minutes per fit (50k landmarks, 300 trees, 8 cores) | No GPU support in scikit-survival; fewer cores | Local |
| DeepSurv | About 0.1–1 s per full-batch step on 341k × 24; minutes per configuration | Faster per step, but upload and setup cost more than they save | Local |
| WTTE-RNN | About 10–30 s per epoch (341k sequences × 60 bars × 6 channels); about 1,000 epochs over tuning, walk-forward and validation: roughly 3–8 h | Likely 5–15× faster per epoch | Local, unless §6.3 |

### 6.3 Placement rule (fixed now, applied at step 0, compute only)

1. Step 0 runs **locally** for all three models and estimates each model's total wall time for steps 1–4.
2. RSF and DeepSurv always run locally.
3. WTTE-RNN runs locally if its estimated local total is **≤ 8 hours**. Otherwise **all** its steps (tuning, walk-forward, validation) run on Colab GPU, so that the configuration chosen in step 1 and the fits it is compared with share the same hardware. Step 0 is then repeated on Colab (timing only) and logged.
4. Any model whose estimated walk-forward time on its assigned machine still exceeds **8 hours** skips step 3 (tuning and validation only).

None of these decisions looks at an outcome. They are logged in `results/flex/compute_check.json` and committed before step 1.

### 6.4 Code requirements (both machines)

- **Device-agnostic:** `torch.device("cuda" if available else "cpu")`, with no code path that differs by device except the device itself.
- **Checkpointing:** neural fits save a checkpoint every epoch (model, optimizer, epoch, random state) and resume from it, because Colab sessions can disconnect. A resumed fit must end where an uninterrupted fit would; this is tested on CPU.
- **Determinism:** `torch.manual_seed`, `torch.use_deterministic_algorithms(True)` and cuDNN deterministic mode on both machines. If deterministic GPU kernels are unavailable or too slow for the LSTM, the run says so in the log. The 3-seed ensemble (§2.3) is the model either way.
- **Provenance per trial:** the trials log records the machine (`local` / `colab`), device name, torch and CUDA versions, and the commit, in the `setting` column.

### 6.5 Colab procedure (only if §6.3 moves WTTE-RNN)

1. **Locally**, at the committed state: build the WTTE inputs (60-bar tensors, landmark times and events, splits, σ terciles) into `data/derived/flex/wtte_inputs.npz` with a SHA-256 recorded in `results/flex/colab_inputs.json` (committed). `data/` stays out of git; the copied read-only inputs never leave the machine.
2. Upload that one file to Google Drive (private). It contains derived numeric arrays only — no API keys, no `.env`.
3. **On Colab:** clone the repository, check out **the exact commit**, `uv sync` from `uv.lock` (with the CUDA build of torch, recorded), verify the input file's SHA-256, then run `python -m penny_hazard.phase7 <step> --model wtte --inputs <path>`. The runner refuses to start on a dirty checkout or a checksum mismatch, as it does locally.
4. Download the outputs (`results/flex/…` and the trial rows), copy them into the local repository and commit them locally with the Colab commit hash and machine noted. The trials log stays a single local file.
5. A Colab session that dies mid-step resumes from its checkpoint. A step that has to restart from scratch keeps its seed, and the restart is noted in the log. It is not a second look: no outcome is computed before a fit finishes.

---

## 7. Code layout

| File | Content |
|---|---|
| `src/penny_hazard/flex.py` | `RandomSurvivalForestModel`, `DeepSurv`, `WTTERNN` (fit / predict with the §2.1 contract), Efron partial likelihood, discrete Weibull loss |
| `src/penny_hazard/sequences.py` | 60-bar input tensors per landmark (§3.3), with the truncation guarantee |
| `src/penny_hazard/phase7.py` | Runners: `python -m penny_hazard.phase7 {compute-check, tune, develop, validate}` |
| `tests/test_flex.py`, `tests/test_sequences.py` | §4 |

Reused unchanged: `models.Preprocessor`, `models.sigma_terciles`, `walkforward` (folds, metrics, paired bootstrap, `append_trials`), `models.validation_split`.

---

## 8. Deliberately out of scope

- **Neural discrete-time hazard** (logistic hazard network, the neural analogue of the level-2 discrete-time model): a natural fourth model, but not in the specification; adding it now would add a comparison after seeing Phase 6. Left for a separately pre-registered extension if wanted. A **tree-based** discrete-time hazard was added later as such an extension: §9.
- **Hyperparameter search beyond §3's grids**, ensembles of different model types, and recalibration of Phase 7 outputs.
- **Test A / Test B** for Phase 7 models (§1). The separate open question — whether the Phase 9 level-2 models are used as fitted on development or refitted on development + validation — belongs to Phase 9 and must be settled before Test A (`PROGRESS.md`).

---

## 9. Extension: discrete-time gradient boosting on GPU (XGBoost), separate repository

> Added **2026-10-24** by owner decision. This was **after** the Phase 6 validation, the Phase 8 overlay and Test A had been seen, and **before** any fit of this model. Pre-registered here; binding from the commit that adds this section.
> It is **not** part of Phase 7's exit criterion, and it never changes the H1 selection (level 2, Phase 6).
> Repository: `PennyStock_survival_xgb` (package `penny_xgb`), separate from this one, like this project is from its sibling. It reads the Phase 7 input bundles (§9.6) and imports `penny_hazard` from a checkout of this repository at a recorded commit, for metrics and reference models.

### 9.1 Question

Does a flexible, **interaction-capable** discrete-time hazard, fitted on **all** development landmarks, add to the level-2 discrete-time hazard? Level 2 uses splines on 5 features, linear terms for the rest, and no interactions. This model is the tree analogue of level 2. It complements the random survival forest, which can only use a subsample of ≤ 50,000 landmarks on CPU (§3.1, Phase 7 timing probe), while gradient boosting on a GPU can use all of them.

### 9.2 Method

- **Person-period rows.** One row per landmark and per bar k = 1…T, where T is the event bar or the censoring bar. The target is y = 1 at the event bar and 0 otherwise. This is the same expansion as level 2 (`models.person_period`), about 6.8 million rows on all development landmarks.
- **Model.** h(k | x) = σ(f(x, k)), where f is a sum of regression trees fitted by XGBoost:
  - objective `binary:logistic`, `tree_method = "hist"`, `device = "cuda"`;
  - inputs: the **22 frozen features as they are** plus **k** as a numeric input, so the trees model the baseline shape in k and its interactions with the features;
  - no scaling, which trees do not need, and no imputation: XGBoost routes missing values natively.
- **Survival.** S(k | x) = ∏_{j ≤ k} (1 − h(j | x)) and F = 1 − S. This is the §2.1 contract, non-decreasing by construction. No recalibration.

### 9.3 Tuning (development only, the §2.2 split)

- **Fixed:** learning rate 0.05, row subsample 0.8, column subsample 0.8, `reg_lambda` 1, `max_bin` 256, up to 3,000 rounds.
- **Grid (4 configurations, simpler first):**

  | Order | `max_depth` | `min_child_weight` |
  |---|---|---|
  | 1 | 3 | 100 |
  | 2 | 3 | 20 |
  | 3 | 6 | 100 |
  | 4 | 6 | 20 |

- **Rounds.** Early stopping after 100 rounds without improvement in the **tune-test person-period log-loss**. The best round count is then **fixed** for every later fit, as epochs are for the neural networks (§2.2).
- **Selection.** The lowest IPCW Brier at k = 20 on tune-test. Ties within 1e-5 go to the configuration listed first.

### 9.4 Randomness

Every fit after tuning is a **3-seed ensemble** (seeds 0, 1, 2, which drive the row and column subsampling), with survival curves averaged (§2.3). GPU histogram building may not be bit-reproducible, so each trial records the device, the CUDA version and the XGBoost version.

### 9.5 Evaluation and decisions

- **Development walk-forward (2018–2022):** reported, nothing selected.
- **Validation (2023–2024):** fitted on all development landmarks and compared with B2 (§7.3 of `PROJECT.md`) and with the selected level-2 model (§2.5). This is the third look at validation, so it is **descriptive**.
- **Test A:** already seen for the other models, so reported **descriptively only**. It is not a test of this model.
- **Test B (forward, evaluated on or after 2027-05-31) is the confirmatory test of this extension:**
  - fitted on development only, as the main models are (`PROJECT.md` §7.4);
  - §7.3 vs B2 and §2.5 vs level 2, for E1 and E2;
  - reported next to the main project's Test B results. The extension adds two comparisons per event, and this multiplicity is stated.
- **Interpretation:** SHAP contributions (XGBoost `pred_contribs`) on tune-test, descriptive only.

### 9.6 Data, logging, compute

- **Inputs:** the Phase 7 bundles exported at `4177a2c` (`results/flex/colab_inputs.json`): development frames with the tune-split mask, and validation frames. They are verified by SHA-256 on load. The raw copied data never leaves the local machine. Test B frames will be exported the same way once the forward data exists.
- **Logging:** the extension keeps its **own** `trials_log.csv`, with the same columns and run-once guards. Every run needs a clean tree, and the trial records both repositories' commits.
- **Compute:** a Colab GPU runtime (T4 or better). Local CPU is used for tests only.
- **Tests before any outcome run** (synthetic data, CPU):
  - row order and monotone F(k);
  - the person-period expansion equals level 2's;
  - on synthetic data driven by an interaction, it beats the level-2 discrete-time hazard;
  - same seed on CPU gives the same predictions.

---

## Amendments

Changes after the binding commit (`bb78f0f`), each dated and made before the step it affects.

- **2026-10-23, before step 0 (implementation details, no outcome seen):**
  1. Checkpoint and resume (§6.4) are implemented for **WTTE-RNN only**. DeepSurv always runs locally (§6.3, point 2) and trains full-batch in minutes; checkpointing every step would cost more than restarting a fit.
  2. Step 0 times **partial fits** on each event's tune-train set: RSF one full fit at the most expensive grid point (min_samples_leaf 50, max_features 0.5) plus prediction on 5,000 landmarks; DeepSurv 5 full-batch steps and one monitor pass of the largest network (2 × 64); WTTE-RNN one epoch and one monitor pass of the largest network (hidden 64). Estimates use the maximum step / epoch counts (1,000 / 40), so they are upper bounds; neural-network cost is taken as proportional to training rows, RSF fit cost as fixed (50k subsample).
  3. WTTE-RNN's head bounds β with `clamp(softplus(b), 0.05, 5)` as written in §3.3; the head is initialized at α = α₀, β = 1.
  4. The B2 (recalibrated) and level-2 models are refitted inside the Phase 7 develop and validate runs to obtain paired per-landmark Brier terms; they are deterministic, are not logged again as trials, and the validate run prints their difference from the Phase 6 validation numbers (expected 0).

- **2026-10-23, step 0 stopped; phase deferred (owner decision, no outcome seen):** step 0 was stopped after 35 minutes, still inside the first RSF timing fit (E1, most expensive grid point); nothing was written. The §6.2 estimate for RSF ("minutes per fit") was wrong by more than an order of magnitude. Phase 7 is deferred as a **perspective, to be run later as a Google Colab notebook** (paid subscription). When resumed: §6.1–6.3 apply with Colab as the machine for **all three models**, step 0 is re-run there first, and any change to the RSF grid, tree count or subsample is recorded here, dated, before step 1. Until then no Phase 7 model is fitted on outcomes.

- **2026-10-24, §9 location (owner decision, before any fit of the extension; no outcome seen):** the extension does not get its own GitHub repository. It lives on the branch **`PennyStock_survival_xgb`** of this repository, as its own uv project in **`xgb/`**, with its own dependencies, `xgb/trials_log.csv`, `xgb/results/` and tests. `penny_hazard` is the enclosing repository (editable path dependency `..`), so one clone serves Colab. Method, grid, splits and decisions of §9 are unchanged.

- **2026-10-24, §9 merged into `main` (owner decision, after the extension's validate and Test A runs):** the `xgb/` project was merged from the branch `PennyStock_survival_xgb` into `main`. Code, results (trials 1–14 in `xgb/trials_log.csv`) and protocol are unchanged by the merge. **Open TODO:** pre-register the Test B overlay comparison (R3 with the XGBoost E2 exclusion vs R3 with the level-2 E2 exclusion vs R1) before any Test B data exists; see `xgb/README.md`, Conclusion and perspective.

- **2026-12-26, DeepSurv and WTTE-RNN on Colab (owner decision, before any fit of either model that sees an outcome):**
  1. **What was known.** Validation, Test A and the XGBoost extension (§9) had all been seen when this phase was resumed. The models, inputs, grids, splits, selection rule and the §2.5 rule are **unchanged**. Every result is descriptive, as §1 already states, and neither model goes to Test A or Test B.
  2. **Scope.** The two neural networks run without the random survival forest, which stays pending on its own branch. Phase 7's exit criterion therefore stays open.
  3. **Machine.** All steps of both models run on one Colab GPU type (§6.1–§6.3 are replaced for them). A local timing on 4 CPU threads, with nothing scored, gave 0.28–0.80 s per DeepSurv step and 12–32 s per WTTE-RNN epoch on tune-train, up to about 16 h in total if no fit stopped early.
  4. **Step 0 on Colab** (`probe`) times the largest network of each kind and repeats it with the same seed. §6.3 point 4 applies: a walk-forward with an upper bound above 8 h is skipped.
  5. **Runner.** `penny_hazard.deep` replaces the command of §6.5. Outputs go to `results/deep/`. Inputs are the Phase 7 bundle (exported at `4177a2c`) plus the §3.3 sequences (`seq_*`, recorded in `results/deep/inputs.json`), all checked by SHA-256.
  6. **Commit between tuning and evaluation (§5, step 2).** Colab cannot commit, so `chosen.json` is written once to Drive, and the tune step refuses to run again. It is committed with the results.
  7. **Determinism.** The Efron risk sets use a matrix product instead of `cumsum`, which has no deterministic CUDA version; the values are the same. Checkpoints also store the GPU random state. On a GPU, an operation without a deterministic version warns instead of stopping, and the probe records whether a same-seed repeat is identical.

## References

- Ishwaran, H., Kogalur, U. B., Blackstone, E. H. & Lauer, M. S. (2008). Random survival forests. *Annals of Applied Statistics* 2(3).
- Katzman, J. L. et al. (2018). DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. *BMC Medical Research Methodology* 18.
- Martinsson, E. (2016). *WTTE-RNN: Weibull Time To Event Recurrent Neural Network.* MSc thesis, Chalmers University of Technology.
- Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *JASA* 72(359).
- Breslow, N. (1974). Covariance analysis of censored survival data. *Biometrics* 30(1).
