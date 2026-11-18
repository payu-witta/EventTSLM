# EventTSLM

Conditioning pretrained time-series foundation models (TSFMs) on timestamped text events.

Event text goes through a text encoder, a fusion step, and a frozen TSFM backbone that produces the forecast. Each of the three is a swappable component chosen by name in the config.

## Layout

encoders/
- text to vectors (`sentence`: any sentence-transformers model, whole text or chunked, optionally keeping the chunk sequence), plus PCA and pooling

fusion/
- how the vectors reach the backbone: `film` (scale and shift of backbone hidden states), `cross_attention` (backbone hidden states attend over a metadata token and masked text chunk vectors of any encoder dimension), or `covariates` (past covariate channels)

backbones/
- frozen TSFMs: `exaone`, `timestral`; `naive.py` is the zero-change baseline

pipeline/
- prices, event timing, SEC filings, the earnings cohort, training, evaluation, and the EventTSLM composer

scripts/
- data fetching, the earnings cohort build, and the experiment runners

configs/
- one YAML per experiment with its encoder, fusion, and backbone blocks

To add a component, write the class in its folder, register it in that folder's `__init__.py`, and give it a test config in `tests/test_encoders.py`, `tests/test_fusion.py`, or `tests/test_backbones.py`. The contract tests there then check it.

## Setup

Python 3.12. On Windows with an NVIDIA GPU, install torch from the CUDA index first:

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Put an SEC contact line such as `EventTSLM research you@example.edu` in `secrets/sec_user_agent.txt` or set `SEC_USER_AGENT`. Set `HF_HOME` to a drive with room for the model weights.

## Run

| step | command |
|---|---|
| prices | `python scripts/fetch_prices.py configs/universe.txt` |
| 8-K events | `python scripts/fetch_events.py configs/universe.txt` |
| tests | `python -m pytest -q` |
| zero-shot pilot | `python scripts/run_pilot.py --device cuda` |
| earnings cohort | `python scripts/build_earnings.py --device cuda` |
| trained fusion | `python scripts/run_continued.py --device cuda` |
| synthetic check | `python scripts/synthetic_control.py --device cuda` |

Outputs go to `runs/` and data to `data/`, both gitignored. `run_continued.py` locks its protocol before scoring the test split. For Colab, run `bash scripts/sync_drive.sh` and open `notebooks/pilot_colab.ipynb`.

## Data and models

| what | source | terms |
|---|---|---|
| prices | Yahoo Finance via yfinance | personal use only, never commit or share |
| events | SEC EDGAR 8-K filings | public |
| EXAONE | LG-AI-Research/EXAONE-Forecast-for-Finance-1.0 | EXAONE license 1.2 NC, research only |
| Timestral | mistralai/Timestral-28M and -5M | Apache 2.0 code, modified MIT weights with a revenue clause |
| text encoder | BAAI/bge-small-en-v1.5 | MIT |

Alternative encoders are loaded through sentence-transformers:

`configs/xattn_finbert.yaml`
- mean of the last-layer token states, with no normalize layer

`configs/xattn_finlang.yaml`
- CLS vector with a normalize layer

Exact revisions are pinned in `configs/`.

## Boilerplate filter

`configs/boilerplate_bge.yaml` and `configs/boilerplate_finlang.yaml` are the cross-attention configs with repeated sentences removed from each release before encoding. The filter runs in the cohort build, so the run has three steps:

```
python scripts/build_earnings.py --config configs/boilerplate_bge.yaml --out runs/boilerplate --device cuda
python scripts/build_chunks.py --config configs/boilerplate_bge.yaml --out runs/boilerplate_bge
python scripts/run_xattn.py --config configs/boilerplate_bge.yaml --out runs/boilerplate_bge
```

Both configs read the filtered cohort from `runs/boilerplate/cohort` through `source_cohort`, so the FinLang run reuses the first step. `build_earnings.py` refuses a `boilerplate` config without its own `--out`, because the default would overwrite the locked cohort in `runs/pilot_continued`.

The `boilerplate` block takes these keys:

`lookback`
- a sentence is cut when the same company printed it word for word in one of its last `lookback` filings, ordered by availability time. Numbers are part of the comparison, so a sentence with new figures is kept.

`min_keep`
- a release is kept whole when less than this share of its characters would survive

`nb`
- optional Naive Bayes step that also cuts reworded boilerplate. It trains on the sentences the repeat rule cut or kept in the train period, and never cuts a sentence holding a number. Its keys are `alpha` (smoothing), `min_companies` (a token must be used by this many companies), `min_sentences` (and appear in this many sentences) and `threshold` (cut at this score or above). Leave the block out to run the repeat rule alone.

## Leakage audit

Run `python scripts/audit_data.py --help` for read-only event, SEC timestamp, price, donor and cohort checks. Supply the cohort arrays and embedding cache to check saved tensors against their sources. Supply raw prices to list context and label windows that cross corporate actions. The report lists which checks ran and separates errors from review warnings.

Earnings text uses EX-99.1, else the first exhibit 99. Item 2.02 overrides that choice only by naming one different readable exhibit, and the primary document is the last resort. New cohorts record source hashes and selection reasons.
