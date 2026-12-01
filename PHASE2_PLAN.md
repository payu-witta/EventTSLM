# Phase 2 plan: which features make the best weekly volatility forecaster?

Draft for Neal to read and change. Built on Payu's merged `volrisk/` code (PR #6). Not committed.

---

## 1. The one-sentence goal

Find the feature set that makes Payu's LightGBM forecast **next week's volatility** better than the best standard forecasters, by testing **every combination** of foundation-model (TSFM) features on top of the classic features.

---

## 2. What already exists (Payu's PR #6)

```
 for every stock, every trading day t
 ┌──────────────────────────────────────────┐
 │ FEATURES built only from data up to day t │
 │  • past volatility (1d, 5d, 22d, 66d, 1y) │
 │  • high-low ranges, overnight gaps        │
 │  • volume, market moves, VIX, S&P 500     │
 │  • calendar, days since last earnings     │
 │  • (optional) Chronos-2 forecast features │
 └──────────────────────┬───────────────────┘
                        ▼
              ┌───────────────────┐
              │  LightGBM (trees) │
              └─────────┬─────────┘
                        ▼
     forecast of next week's realized variance
     (sum of squared daily returns, days t+1 … t+5)
```

| Piece | What Payu has |
|---|---|
| **Target** | log of next-5-day realized variance per stock |
| **Base features** | 39 columns in 8 groups: `rv`, `range`, `gap_signed`, `volume`, `market`, `vix`, `calendar`, `since_er` (see `volrisk/candidate.py`) |
| **TSFM features** | Chronos-2 forecasts the next 5 days of a volatility series, then gets squeezed into 3 columns: median forecast, mean forecast, and spread (q90 − q10, how unsure it is) |
| **TSFMs already wired in** | Chronos-2, a **random-weights Chronos-2** (a control), EXAONE; forecasts and embeddings are cached |
| **Baselines** | last-week RV, last-month RV, EWMA, HAR (per stock and pooled), GARCH(1,1)-t, LightGBM on HAR features, HAR + calendar, HAR + range |
| **Main score** | **QLIKE** (the standard volatility loss), plus log-MSE, per-day rank correlation, √MAE |
| **Significance** | Diebold-Mariano test and block bootstrap on daily loss differences |
| **Validation** | walk-forward folds: validate on 2017, 2018, 2019, 2020, 2021; train on everything before each one |
| **Locked data** | 2022 onward, a 46-stock holdout universe, and a 100-stock fresh universe, all behind env-var locks |
| **Result so far** | beats GARCH and HAR by **20–24%** on 100 stocks it never saw; TSFM features add about **2%** |

**Phase 2 question:** is that 2% real, which TSFMs give it, and do several TSFMs together give more?

---

## 3. LightGBM in 5 minutes (since you asked)

**One tree** asks yes/no questions about the features and ends in a number:

```
              last week's vol > 2%?
               /               \
             no                 yes
             /                    \
     VIX > 20?               gap today > 1%?
      /     \                  /        \
   0.8%    1.1%             1.9%       2.6%    ← forecast
```

**Boosting** means building trees one after another. Each new tree is trained to fix the **leftover errors** of all the trees before it. After a few hundred small trees, the sum is a strong forecast. Early stopping picks when to stop, using the last year of the training window as a check.

### What this means for your 15 vs 17 vs 20 features question

| Question | Answer |
|---|---|
| Will it use every feature? | No. At each split it picks the one feature that helps most right then, so useless features often get **zero splits**. Extra columns usually cost little. |
| So more features is always fine? | Mostly, but not always. With noisy features it can still chase noise, and `feature_fraction: 0.8` (each tree sees a random 80% of columns) makes extra junk columns crowd out good ones some of the time. |
| If 2 TSFM columns repeat what `lrv5` already says? | The trees **split the credit** between them. Each looks half as "important", but the forecast barely changes. So **importance ≠ value.** |
| How do we know a feature *adds* something? | Train the same model **with and without** it, same folds, same seeds, same settings, and compare out-of-sample loss. That's an **ablation**, and it's the backbone of this plan. |
| Model 1 (15 features) vs model 2 (20 different features)? | Hard to read, because two things changed. Only compare models where **one thing changed**: nested sets (15 → 17) or same-size swaps. |

---

## 4. The experiment, as a picture

```
                    ┌─────────────────────────────┐
  price history ──► │  TSFM zoo (frozen, no       │──► cached forecast features
  (per stock)       │  training): Chronos-2,      │    per model × series:
                    │  TimesFM, Moirai, TiRex, …  │    med, mean, spread
                    └─────────────────────────────┘
                                   │
   39 base features ───────────────┤
                                   ▼
            ┌──────────────────────────────────────────┐
            │  ABLATION GRID: for every subset S of the  │
            │  TSFMs (0, 1, 2, 3, … all), train LightGBM │
            │  on  base + features(S)                    │
            │  same folds · same params · 3 seeds        │
            └──────────────────────┬───────────────────┘
                                   ▼
             results table: QLIKE per subset per year
                                   ▼
             pick ≤ 3 finalists on 2017–2021 only
                                   ▼
             ONE locked read: 2022+, fresh 100 stocks
```

---

## 5. Stages

### P2.0: Reproduce Payu's number on your Mac (≈ 1 day)
- **Data gaps:** your laptop has `data/prices/raw.parquet` (50 stocks) but **not** `data/prices/external/` (VIX and S&P 500), the holdout, or the fresh universe. Get them from Payu, or run `scripts/fetch_external.py`.
- Run the baselines and Payu's best config on the 2017–2021 folds. Match his numbers within rounding.
- **Done when:** our table matches his. Otherwise every later comparison is suspect.

### P2.1: Build the TSFM zoo (≈ 2–4 days, mostly GPU time)

Each model is **frozen**: no training. It just reads each stock's history and forecasts the next 5 days.

| Model | From | Notes |
|---|---|---|
| Chronos-2 | Amazon | ✅ already cached |
| Chronos-2, random weights | control | ✅ already exists; tells us if **pretraining** matters or just the architecture |
| EXAONE-Forecast | LG | ✅ already wired in |
| Chronos-Bolt | Amazon | fast, small |
| TimesFM 2.x | Google | |
| Moirai 2 | Salesforce | |
| TiRex | NX-AI | |
| Timestral | Mistral | ✅ already in our cache from earlier work |
| Toto | Datadog | trained on monitoring data; an interesting "wrong domain" test |

*Check each one's license, size, and whether it runs on a Mac before adding it.*

**What to forecast**, i.e. which input series:

| Series | Meaning | Status |
|---|---|---|
| `lpk1` | daily high-low range (log) | ✅ Payu's default |
| `lrv1` | daily squared return (log) | ✅ supported |
| `mkt`, `vix` | market vol and VIX | ✅ supported |
| raw returns / price | what you first described | new; gives a "TSFM-implied vol" from the forecast spread |

**Why we mostly forecast volatility series, not prices:** price forecasts from these models sit close to "no change", so they carry little signal. Their *spread*, how unsure the model is, does carry volatility information. Volatility series are smoother and easier to forecast. We test both.

**Feature recipe per (model, series):** `med`, `mean`, `spread`, the same 3 columns as Payu's. Fixed for every model so the comparison is fair.

**Output:** one cached parquet per (model, series), using `scripts/cache_tsfm.py`, extended with new backbones in `volrisk/tsfm.py`.

### P2.2: The ablation grid (the main experiment, ≈ 2–3 days)

**Grid A: TSFM combinations.** With K models on one series:

| Run set | # models | Count (K = 8) |
|---|---|---|
| base only | 0 | 1 |
| base + each one alone | 1 | 8 |
| base + every pair | 2 | 28 |
| base + every triple | 3 | 56 |
| base + all | 8 | 1 |

That's 94 configs × 5 folds × 3 seeds ≈ 1,400 LightGBM fits. Each fit takes about a minute on this data, so it fits overnight. If K gets big, do all singles and pairs, then a **greedy forward search** (keep adding the best next model).

**Grid B: base-feature groups.** Leave-one-group-out over the 8 groups, plus add-one-group starting from HAR only. This shows which classic features carry the model.

**Grid C: controls, so we don't fool ourselves.**

| Control | Catches |
|---|---|
| **Random-weights TSFM** with the same 3 columns | "it's just the transformer shape, not pretraining" |
| **Shuffled TSFM**: columns permuted across stocks within each day | "any extra column helps a little" |
| **3 pure-noise columns** | your 15-vs-17 question: does adding *any* 2–3 columns change the score? |
| **TSFM alone** (zero-shot, calibrated, no LightGBM) | "the TSFM is already a good forecaster by itself" |
| **TSFM features only**, no base features | how much the TSFM knows on its own |

**Fixed across all runs:** Payu's `CONFIG["params"]`, the same 5 folds, early stopping on the last 252 sessions of each training window, and 3 seeds. We tune hyperparameters **once** on base-only, then freeze them. A sensitivity check re-tunes the top 3 configs to make sure the ranking holds.

### P2.3: Analysis: what's actually being used? (≈ 1–2 days)
- **Ablation deltas:** QLIKE change vs. base, per year, with bootstrap intervals. This is the main evidence.
- **Feature importance:** gain importance and **SHAP** per fold. Correlated features split credit, so read these together with the ablations.
- **Permutation importance** on validation years: shuffle one column and see how much worse the model gets.
- **Where it helps:** the gain split by calm vs. stressed weeks (2020!), near vs. far from earnings, high- vs. low-vol stocks.
- **Your classification lens:** call a week a **"vol spike"** if its realized vol is in the top 10% for that stock, then report precision, recall, F1, and PR-AUC for each model's top-decile forecasts. This is easy to explain, and it's what a trader cares about.

### P2.4: Pick and confirm (≈ 1 day)
- **The winner's curse:** if you test ~100 configs, the best one looks good partly by luck. So:
  - Choose at most **3 finalists** from 2017–2021 only. Use the **Model Confidence Set** (Hansen et al.) to see which configs are statistically tied for best.
  - Write the finalists and rule down **before** unlocking.
  - **One read** on locked data: 2022+ for the 50 dev stocks, plus the 46-stock holdout and the 100-stock fresh universe. Report all three, even if they disagree.

### P2.5: Text add-on, later (optional)
- Add FinBERT/FinLang embeddings of earnings releases as an **event-only** feature group: zero on normal days, filled in earnings weeks. `since_er` already exists.
- This is kept separate so the core forecaster stays general: usable on any stock, any week.

### P2.6: Downstream use (after this phase)
- Feed the forecast into a tradable rule: position sizing by forecast vol, vol-targeting, or option-selling filters. Separate plan.

---

## 6. What "beat the best" means here

| Opponent | Why it matters |
|---|---|
| HAR (per-stock and pooled) | **the** standard realized-vol model; must beat |
| GARCH(1,1)-t | the classic textbook model |
| LightGBM on HAR features only | shows the gain isn't just "trees vs. regression" |
| Payu's current best (base, no TSFM) | the bar phase 2 must clear |
| Chronos-2 zero-shot | the "just use a foundation model" answer |

The main metric is QLIKE, with Diebold-Mariano and block-bootstrap intervals. The secondary metrics are log-MSE, rank correlation, and spike F1.

---

## 7. New files (planned)

| File | Purpose |
|---|---|
| `volrisk/tsfm.py` (edit) | loaders for the new TSFMs |
| `scripts/cache_tsfm.py` (edit) | `--backbone` choices for the new models, plus a `returns` series |
| `scripts/ablate_vol.py` | builds the run grid (subsets × seeds × folds), runs it resumably, writes one results table |
| `scripts/vol_report.py` | ablation deltas, SHAP and permutation importance, spike precision/recall, Model Confidence Set |
| `configs/phase2_grid.yaml` | the frozen settings: TSFM list, series, params, seeds, folds |
| `tests/test_ablate_vol.py` | the grid is complete, configs differ only where intended, nothing reads locked data |

Results stay in `runs/` and in PR text, not in git.

---

## 7b. Execution plan for P2.0 and P2.1 (this round)

Each stage runs **design → implementation → test → code**, and a fresh reviewer agent checks the work at the start (design) and at the end (results and code). Heavy compute stops at P2.1: we only smoke-test on a small sample, because full TSFM caching needs a decision on where it runs.

### P2.0: reproduce Payu's setup locally (light CPU)

| Step | What |
|---|---|
| Design | Treat `candidate.CONFIG` as Payu's model: LightGBM on 39 base features, TSFM off. Reference = `har_pooled` and `garch`. Payu's own trial ledger is on his machine, so ask him for `DONOTCOMMIT/trials.tsv` to compare exact numbers. |
| Data | `scripts/fetch_external.py` → `data/prices/external/{vix,gspc}.parquet` (VIX and S&P 500 from Yahoo) |
| Run | `run_vol.py baselines` (5 folds), then `run_vol.py trial --name p20_base` with the default config |
| Pass if | Our LightGBM beats `har_pooled` and `garch` on pooled QLIKE, the 95% interval is below zero, and it wins in at least 4 of 5 years. Also record runtime per fold, which sets the P2.2 compute budget. |
| Test | the existing `tests/test_volrisk*.py`, run on their own (macOS OpenMP clash with torch) |
| Code | none expected; only local data and `runs/` outputs |

### P2.1: TSFM zoo, built and smoke-tested (no full caching yet)

| Step | What |
|---|---|
| Design | Every TSFM writes **exactly Payu's cache format**: parquet indexed by (date, ticker), columns `q{level}_h{1..5}` with at least q0.1 / q0.5 / q0.9, the same 512-day context ending on day t, the same series (`lpk1` by default), plus a JSON with the sha256. This lets `run_vol.py` and the grid use any model without changes. |
| Adapters | one small function per model: contexts → quantiles[n, 5, levels]. Models whose packages clash with ours get their own venv, like GLiDE did. |
| Runner | `scripts/cache_tsfm_zoo.py --backbone NAME --series lpk1 --limit N --device {cpu,mps}` reuses `cache_tsfm.py`'s context builder and writer. |
| Checks per model | finite values; quantiles sorted; **no look-ahead** (changing data after day t leaves the forecast unchanged); a sanity check that the median forecast rank-correlates with last week's log vol |
| Compute report | rows/second on the Mac for each model on a 512-row sample → hours for the full run (~85k rows). This is the input for deciding laptop vs. Payu's GPU. |
| Test | `tests/test_tsfm_zoo.py` with a fake backbone: format, index, columns, no look-ahead |
| Stop | before any full-size cache run |

## 7c. Results so far (2026-11-24, dev folds 2017–2021 only)

**P2.0: baselines and LightGBM run locally. Pooled QLIKE (lower = better):**

| Model | QLIKE | vs HAR |
|---|---|---|
| HAR pooled | 0.627 | — |
| GARCH(1,1)-t | 0.578 | −7.8% |
| **HAR + earnings timing (`har_cal`)** | **0.504** | **−19.7%** |
| LightGBM, default `CONFIG` (3 seeds) | 0.554–0.559 | −11.3% |
| LightGBM, gamma loss on `har_cal` | 0.516 | −17.7% |

- The default config does **not** reproduce Payu's headline: its range vs. GARCH crosses zero, it loses 2020, and it loses to `har_cal`. **We need Payu's frozen configs (u009/u030), his `trials.tsv`, and his Chronos-2 cache.**
- Seed noise is ~0.8% pooled (up to 2.8% in 2020), so every grid arm needs 3 seeds.
- All 5 folds of one LightGBM fit take **~10 s**, so the grid itself is cheap; only TSFM caching costs compute.
- Reviewer: use default LightGBM (3 seeds) as the grid's "base only"; also report every arm vs. `har_cal` and without 2020.
- Payu's tests pass except `test_volrisk_candidate.py`, which hangs at the first torch test after LightGBM (the macOS OpenMP clash).

**P2.1: all 9 adapters work on a 512-row sample (Mac CPU):**

| Model | rows/s | full run (~87k rows) | Where to run |
|---|---|---|---|
| Moirai 2 (small) | 653 | ~2 min | Mac |
| Chronos-Bolt (small) | 478 | ~3 min | Mac |
| Chronos-2, random weights | 101 | ~14 min | Mac |
| Chronos-2 | 79 | ~18 min | Mac |
| TimesFM 2.5 | 34–48 | ~30–45 min | Mac |
| Timestral 28M | 45 | ~32 min | Mac |
| EXAONE | 18 | ~80 min | Mac overnight or GPU |
| TiRex | 8 | ~3 h | GPU preferred |
| Toto (1024 samples) | 0.2 | ~120 h | **GPU only** |

All are batch-invariant (no cross-stock leakage), use the same contexts and deciles, and their median forecasts rank-correlate 0.91–0.94 with last week's vol. The random control scores 0.55, as it should.

**Fixes after the P2.1 review:**
- Caches are written as `zoo_*`, so they never overwrite Payu's 21-level caches.
- The batch check now uses a sample that mixes history lengths (15% short) and treats NaN as a failure.
- Runs save every 5,000 rows and resume.
- Every model revision is pinned, and the JSON records package versions and the contexts' sha256.
- Toto uses 1,024 samples.
- Timestral's reshape is fixed.
- **TimesFM bug found:** it returns NaN whenever a whole 32-day patch is padding. Short histories are now cut to the longest multiple of 32 (losing under 32 days).

**Still open:** the real training-data cutoffs per model (check model cards), and where the full caching runs.

## 8. Questions to settle tomorrow (with Payu)

1. **Compute:** which TSFMs run on Payu's GPU vs. your Mac? Caching is the slow part.
2. **Data:** can Payu share `data/prices/external`, holdout, and fresh, or should we refetch?
3. **Universe:** stay with the 50 dev stocks for the grid (fast), or widen it?
4. **Horizon:** only 5 days (`VOLRISK_H=5`), or also 1 and 22?
5. **Split of work:** e.g. Neal runs the grid and analysis, Payu adds TSFM loaders, and Sachit runs the controls?
6. **Budget:** how many configs before we're over-searching? Proposal: ≤ 150 in grid A.
7. **Tradable target:** what will the downstream strategy need: point forecasts, quantiles, or spike probabilities?

---

## 9. P2.2–P2.3 design (written before any grid result)

### Forecast caching (full panel)
- One contexts file for all 87,900 dev rows (`lpk1`, 512 days, 2015–2021): `make_contexts.py` with no sampling.
- 8 models run one after another: Bolt, Moirai 2, random Chronos-2, Chronos-2, Timestral, TimesFM, EXAONE, TiRex. **Toto is left out**: ~120 h on CPU, so it waits for a GPU.
- Each run goes through `forecast.py`: batch check, saves every 5,000 rows, `zoo_*` names. The whole runner is detached and wrapped in `caffeinate -i`.

### The grid (`scripts/ablate_vol.py`)
- **Learner fixed for every setup:** `candidate.CONFIG` (LightGBM, L2 loss, the 39 base features, Payu's TSFM groups off), seeds 0, 1, 2, folds 2017–2021, early stopping on the last 252 sessions of each training window. Hyperparameters are never tuned in this grid.
- **TSFM columns per model:** `{model}_med`, `{model}_mean`, `{model}_spread` from `candidate.tsfm_features` on that model's `zoo_` cache (log median and mean of the 5-day variance forecast, q0.9−q0.1 spread).
- **Setups (7 pretrained models, Toto excluded):** none (1) + solos (7) + pairs (21) + trios (35) + all 7 (1) = **65**.
- **Controls (3):**
  - random-weights Chronos-2 solo: "is it the pretraining?"
  - Chronos-2 with its 3 columns shuffled across stocks within each date (seeded): "is it just extra columns?"
  - 3 pure-noise columns (seeded): the "15 vs 18 features" question
- **Zero-shot arms (8):** each model's calibrated median forecast alone, no LightGBM (Payu's `fit_tsfm`).
- **Size:** (65 + 3) × 5 folds × 3 seeds = **1,020 LightGBM fits**. Features are loaded once per run, at ~2 s per fit ≈ **35 min**.

### Metrics (`scripts/vol_report.py`)
- **Primary:** pooled QLIKE of the seed-averaged per-row loss.
  - Δ% vs. "none", with a 95% block-bootstrap interval and a Diebold-Mariano test on daily loss differences (harness code).
  - Number of years improved (of 5).
  - Δ% excluding 2020.
  - Δ% vs. `har_cal`.
  - Seed spread.
- **Model Confidence Set** (`arch.bootstrap.MCS`, 10%) over daily losses of all setups + `har_cal` + GARCH: which setups are statistically tied for best.
- **Spike lens:**
  - Spike = realized vol above that stock's training-period 90th percentile, so the threshold comes from train rows only.
  - Report PR-AUC, plus precision/recall/F1 at the same threshold applied to the forecast.
- **Importance:** LightGBM gain per column for the all-7 setup (refit once, seed 0, per fold). Read it next to the ablation deltas, since correlated columns share credit.

### Decision rule (fixed now)
- **A model "helps" if all of these hold for its solo setup vs. "none":**
  - the 95% upper bound is below 0,
  - it improves at least 4 of 5 years,
  - it beats both the shuffled and the random-weights controls.
- **Finalists:** at most 3 setups from the MCS with the lowest mean QLIKE.
- **This round never reads** 2022+, the holdout, or the fresh universe. That's the separate P2.4 confirmation.

### Tests (`tests/test_ablate_vol.py`)
- The setup list is complete and unique (65 + controls).
- Columns differ between setups only by the intended TSFM columns.
- The shuffled control keeps each date's value set but breaks the stock pairing.
- No row with a target date ≥ 2022-01-03 enters any fold.
- The report's Δ and bootstrap match the harness functions on a toy example.

### Changes after the design review (before any grid result)
- **Fold 2017 doesn't count for TSFM decisions.** Its training rows (2015) have 0% full 512-day contexts. The decision rule uses 2018–2021: a model must improve at least 3 of 4 years. 2017 is still reported.
- **Inference:**
  - The block-bootstrap length comes from `arch.bootstrap.optimal_block_length`, with a sensitivity check at 20 and 60 days. DM lags match the block length.
  - **A/A null:** "none" refit with seeds 3–5 goes through the same rule against "none" with seeds 0–2. If it "helps", the rule is too loose.
- **Multiple testing:**
  - Holm correction on one-sided DM p-values across the 7 solos (family-wise 5%).
  - Pairs, trios and all-7 are descriptive. A combo claims synergy only if it beats its best member.
- **Finalist rule:** the fewest TSFMs whose seed-averaged QLIKE is within one seed-SD of the best grid setup. Any winner must also be reported against `har_cal`.
- **Second learner arm:** gamma loss boosted on `har_cal` (`base=har_cal`) for none, the 7 solos and all-7, because default LightGBM loses to `har_cal`.
- **Controls:**
  - random-weights Chronos-2
  - each model's own columns shuffled within date (7 setups)
  - noise at 3, 6 and 21 columns
  - a **classical HAR forecaster** of the same `lpk1` series, fit on each row's own 512-day context and written as the same 3 columns ("pretraining vs. just forecasting the series")
  - "beats a control" = paired block-bootstrap upper bound below 0
- **Spike lens:** PR-AUC is primary. Precision/recall are at a matched alert rate (each stock's top 10% of forecasts within the year).
- **Importance:** gain summed per model, plus permutation of each model's 3 columns together on the validation years.
- **Hyperparameters are never tuned in this grid.** `CONFIG` was probably chosen on these same folds, which favours "none". The write-up says so.
- **Deferred to P2.4:**
  - each model's training-data cutoff
  - a post-cutoff check (2025-11 to 2026-10 plus the fresh universe), since 2017–2021 may be inside the pretraining data
