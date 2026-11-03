# Protocol v3: one read of the locked windows with a numerical model set (Scientist A, phase 3)

Registered 2026-11-03 under Lead decision D13, before the freeze and before any read. Protocols v1 (with amendments 1 and 2) and v2 remain in force for everything not stated here. The Scientist never creates the authorization file, never creates runs/surprise/UNLOCK outside the guarded scorer's own run, never holds a token and never quotes any statistic of the locked rows beyond counts.

## Windows

Extension universe (primary): period end 2022-01-01 to 2026-06-30, 7,552 examples, 441 firms, 18 fiscal-period quarters 2022Q1 to 2026Q2 (by period-end year: 1,663, 1,683, 1,673, 1,699, 834). Core universe (secondary, descriptive given a paired-interval half-width of about 3 points, stated in every core table): 874 examples, 50 firms, 18 quarters (194, 197, 197, 194, 92). Counts come from the examples tables, which hold every example regardless of window. No label of these rows has been read.

## Design

The development fold machinery continues unchanged into the locked window. For each quarter Q from 2022Q1 to 2026Q2, the training rows are every example with period end before Q's first day whose actual was announced at or before the earliest origin of Q's examples (the purge of harness.chrono_folds), so later locked quarters train on earlier locked quarters once their actuals are known, exactly as the development folds did. Origin rule paper, target y_sue, features, winsorization at the training fold's 1st and 99th percentiles, prediction clip to [-5, 5], model defaults and inner selection (RidgeCV alphas, LightGBM early stopping on the time-ordered last 15 percent of training rows, neural early stopping on the same) all as in phase 1 at the registered defaults. Nothing is retuned.

Models: zero, last, mean_exp, consensus_only, mean8, ar_ols, ridge, lgbm, mlp (seeds 0, 1, 2), tsmixer (seeds 0, 1, 2), and on the extension only ridge_text with the bge_c16k embeddings and 16 PCA components (text block from the frozen text table and embedding cache, every release through 2026-11-02 already embedded, no GPU needed). Neural comparisons use the seed-averaged prediction, per-seed MSE reported alongside.

## Primary comparisons (pass at 3 percent of pooled MSE with the quarter-block and firm-cluster 95 percent intervals of the relative change both excluding zero, never weakened after the read)

P1, extension: ridge against mean_exp. A pass makes "surprise history and public first-filed fundamentals predict the next standardized surprise out of sample" a tier 1 forecast-accuracy claim, with no neural component, no economic claim, and the Yahoo rights caveat of D09.

P2, extension: tsmixer (seed average) against ridge, readings fixed now. Relative change at or below -3 with both intervals excluding zero: the neural model adds value (tier 1). Intervals excluding zero but the change above -3: direction confirmed below the practical threshold (tier 3). Intervals covering zero: equivalent, a confirmed null for the neural model on fresh time (tier 4, confirmation evidence). At or above +3 with both intervals excluding zero: the neural model loses.

## Secondaries (both intervals, descriptive, no tier above 3 whatever the outcome)

ar_ols against mean_exp, ridge against ar_ols (the fundamentals question), tsmixer against ar_ols, mlp (seed average) against ridge, lgbm against ridge, ridge_text against ridge, and every comparison repeated on the core (ridge_text excepted). For every model: pooled MSE, MAE, out-of-sample R squared against mean_exp, per fiscal-period-end year 2022 to 2026 (partial), rows, firms and quarters in every table, and the Diebold-Mariano statistic with Newey-West HAC on the quarterly mean loss differentials as a third statistic.

## Uncertainty

Quarter-block bootstrap (blocks = fiscal-period calendar quarter of the row, 2,000 draws) and firm-cluster bootstrap (2,000 draws) of the per-row relative loss difference, 95 percent, as in protocol v1. Seeds are not independent samples: the neural comparison uses the seed average, the per-seed MSEs show the spread.

## Guarded scorer and freeze

scripts/score_locked.py refuses unless DONOTCOMMIT/locked_authorized.txt exists with the lines head=<40 hex> and hashes_sha256=<64 hex> equal to HEAD and the sha256 of runs/surprise/locked_frozen/hashes.json (written by the Lead only). It refuses on a dirty tree, on any hash mismatch in hashes.json, if runs/surprise/locked_confirmation/results.json exists, and if DONOTCOMMIT/test_access.log already holds a granted line. The pre-flight prints only counts (rows, firms, quarters per universe, frozen files verified) and a failed pre-flight exits without touching the lock. It then creates runs/surprise/UNLOCK with a random token for the run only, deletes it in a finally block, and calls harness.chrono_test with the matching token, so the access log gets exactly one granted line per universe. Nothing else in the clone creates UNLOCK. Both universes run in one invocation. Outputs: runs/surprise/locked_confirmation/results.json (every statistic above, frozen input hashes, sha256 of each saved predictions parquet, start and end times, HEAD) and predictions per model and seed with row identifiers, so the verifier can recompute every number from the saved predictions alone. If the run dies before results.json nothing is consumed, one rerun after an environment-only fix (D10 abort rule).

scripts/freeze_locked.py writes hashes.json over surprise/*.py, scripts/run_surprise.py, scripts/score_locked.py, scripts/freeze_locked.py, the examples and text inputs the scorer reads (runs/surprise/core/paper/examples.npz, examples.parquet, exclusions.json, runs/surprise/sp500/paper/examples.npz, examples.parquet, exclusions.json, runs/surprise/sp500/paper/text_bge_c16k_actual.npz, data/text/sp500/texts.parquet, data/text/sp500/emb_bge_c16k.npz), DONOTCOMMIT/protocol_v3.md and DONOTCOMMIT/freeze_contract.md, plus HEAD. The runner reads no YAML configuration at score time (model defaults live in surprise/candidate.py, which is hashed). hashes.json is committed (force-added under the ignored runs/ path), and the commit that adds it is the frozen head.

## Compute and bounds

CPU for every model under the 8-thread cap. Development clocks: ridge family seconds per fold, LightGBM about 2 s per fold, mlp about 5 s and tsmixer about 18 s per extension fold, so 18 quarters x 3 seeds x 2 models on both universes is about 25 minutes, the whole read about 40 minutes of CPU. Registered stage bound for the single scorer invocation: 120 minutes wall clock. No GPU is needed, and no CUDA job is planned for this phase.

## Dry run

A dry run on development quarters only is allowed through a separate driver that calls the scoring functions with development quarters (period end before 2022) and never calls harness.chrono_test. The real scorer accepts no arguments and no development option.

## Registration block

Appended after the registration commit: commit hash and sha256 of protocol_v3.md and freeze_contract.md, then the frozen head and the sha256 of hashes.json after the freeze commit.

Registration commit 606c965 (2026-11-03 05:10 local): protocol_v3.md 3099422233b1b39641be294ab7950d4e92a6cc72257e35756e516c56279e3013, freeze_contract.md 6268eec3abc38cc228ee504f4c58f5599a1592ccd35724dc852fe7956f4e412d at that commit. The frozen head and the sha256 of runs/surprise/locked_frozen/hashes.json are recorded in DONOTCOMMIT/freeze_record.md and in the phase 3 report, not here, because this file is itself hashed by the freeze.
