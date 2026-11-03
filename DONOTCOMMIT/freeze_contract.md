# Freeze contract: locked-window read of the numerical model set

Written 2026-11-03 05:05 local by Scientist A, before the freeze and before any read, under protocol v3 and Lead decision D13.

## What is frozen

Code: surprise/harness.py, surprise/candidate.py, surprise/text.py, surprise/sft.py, surprise/tables.py, surprise/textdata.py, scripts/run_surprise.py, scripts/score_locked.py, scripts/freeze_locked.py. Inputs: runs/surprise/core/paper/{examples.npz, examples.parquet, exclusions.json}, runs/surprise/sp500/paper/{examples.npz, examples.parquet, exclusions.json, text_bge_c16k_actual.npz}, data/text/sp500/texts.parquet, data/text/sp500/emb_bge_c16k.npz. Documents: DONOTCOMMIT/protocol_v3.md, this file. The scorer refuses on any sha256 mismatch and on a HEAD other than the frozen head.

## Model set and configurations

Phase 1 defaults, unchanged: zero, last, mean_exp, consensus_only, mean8, ar_ols, ridge (RidgeCV alphas 10^-2 to 10^3, median impute, standardize, training-fold winsorization), lgbm (400 trees, learning rate 0.03, 15 leaves, min child 50, feature and row subsampling 0.8, early stopping on the time-ordered last 15 percent), mlp (hidden 64 and 64, dropout 0.1, AdamW 1e-3, batch 128, up to 60 epochs, patience 8, seeds 0 1 2), tsmixer (2 blocks, hidden 32, dropout 0.1, same training loop, seeds 0 1 2), ridge_text on the extension (bge_c16k, PCA to 16 components per slot fit on training documents, mask indicators). Predictions clipped to [-5, 5].

## Expected outcome, from the development folds 2016Q1 to 2021Q4

Extension (8,955 development rows): ridge about 10 percent below mean_exp (development -10.2 percent, block [-15.5, -5.4]), ar_ols about 9.5 percent below mean_exp, tsmixer seed average within about 1 percent of ridge (development +0.1 percent, block [-0.8, +0.9]), ridge within about 1 percent of ar_ols (development -0.8 percent, block [-2.0, +0.5]), lgbm within about 0.5 percent of ridge, mlp about 1.7 percent above ridge, ridge_text about 0.9 percent below ridge (block [-2.3, +0.3]). Core (1,113 development rows): ridge about 15 percent below mean_exp, tsmixer about 1 percent above ridge, mlp about 4.5 percent above ridge, lgbm about 4.6 percent above ridge, ar_ols about 1 percent above ridge, all core intervals about 3 points wide.

Regime note: 2020 development errors were about three times the other years on both universes. Early window years may be elevated the same way (2022 rate shock), and the inflation and rate period could move the ridge and the expanding mean differently. Per-year tables are the diagnostic, not a reading.

## Readings

P1 extension ridge against mean_exp: pass at or below -3 with both intervals excluding zero (expected pass). P2 extension tsmixer against ridge: readings fixed in protocol v3 (expected: intervals covering zero, equivalent, tier 4 confirmation evidence for the neural model). Everything else descriptive.

## What would surprise us and how it is reported

A P1 failure (ridge within 3 percent of the expanding mean or worse) would say that surprise persistence weakened after 2021 and would be reported as such with the per-year table, no re-reading. A P2 pass (tsmixer at or below -3) would be reported as tier 1 for the neural model only if both intervals exclude zero, with the per-seed spread shown. No model, configuration or comparison is added, removed or changed after this contract. No second read.
