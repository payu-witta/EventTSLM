# Leakage audit: T 2022-04-11 and HON 2026-06-29

Audit date: 2026-10-26. Branch: `sachit/leakage-audit`, based on main
`22f44f49`. These dates identify two corporate-action boundaries; they do not,
by themselves, establish a leak. The current origin mapper passes both verified
SEC acceptance-time cases below. The original team's dataset and cohort were
not present in this checkout, so this is not a clearance of those artifacts.

## Source findings

| Case | SEC acceptance (Eastern) | Earliest eligible origin | Price/event interpretation |
|---|---|---|---|
| T, 2022-04-11; accession 0001193125-22-101751 | 2022-04-11 16:46:15 | **2022-04-12** | The closing 8-K arrived after the April 11 close. Using its text in an April 11 context would leak. WarnerMedia's distribution also changes the economic meaning of a T-only price series. |
| HON, 2026-06-29; accession 0000773840-26-000084 | 2026-06-29 06:41:22 | **2026-06-29** | This filing was available before the open. Aerospace distribution at 00:01 and a 1-for-2 HON reverse split at 00:02 must both be considered when interpreting prices. |

Sources:

- [T SEC filing index](https://www.sec.gov/Archives/edgar/data/732717/000119312522101751/0001193125-22-101751-index.html) and [8-K](https://www.sec.gov/Archives/edgar/data/732717/000119312522101751/d315217d8k.htm).
- [April 8 transaction-completion release](https://www.wbd.com/discovery-and-att-close-warnermedia-transaction/) confirms retained AT&T shares plus 0.241917 WBD shares per T share. WBD trading started April 11. The underlying completion announcement predates the later 8-K; timestamp each actual text source separately.
- [HON SEC filing index](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/0000773840-26-000084-index.html) and [8-K](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/hon-20260625.htm), particularly Items 1.01 and 5.03. The report-period date June 25 is not its publication timestamp.
- [Honeywell June 5 announcement](https://www.honeywell.com/us/en/news/press-releases/2026/06/honeywell-board-of-directors-sets-record-date-and-announces-expected-timing-for-spin-off-of-honeywell-aerospace-and-honeywell-reverse-stock-split) specified the planned distribution and reverse split before June 29.

The earnings filter needs special attention: the T closing filing has no Item
2.02 and is excluded by the current rule. **HON does contain Item 2.02**, so it
passes the current `8-K + Item 2.02` proxy. That item furnishes Exhibit 99.2
with historical segment data recast for Aerospace discontinued operations
and Quantinuum deconsolidation; it is not a routine quarterly release. The
old exhibit selector chose EX-99.1, a different corporate-action announcement,
without checking what Item 2.02 referenced. The corrected selector follows
Item 2.02's explicit exhibit references and records source-document hashes and
selection reasons. It falls back to the primary filing when linkage cannot be
established safely. This fixes document selection, but does not classify the
recast as a new quarterly earnings release. See [the HON trace](hon_event_trace.md).

## Implemented checks and fixes

`scripts/audit_data.py` audits local inputs without models or network requests.
It writes JSON with file hashes and returns exit code 1 for errors, 0 for a
completed audit with no errors (warnings can remain), and 2 for invalid CLI
arguments. It refuses an output path that would replace its inputs.

- Raw event checks run before deduplication: missing/naive timestamps,
  conflicting IDs, availability before SEC acceptance, unsupported calendar
  dates, invalid origins, and text arriving after the origin close.
- Optional cached SEC indexes independently check `accepted_at` and the
  existing publication rule `max(accepted_at, filing_date 06:00 ET)`. Missing
  source indexes are warnings, not successful verification.
- Prices must have a unique, ordered NYSE session index. Missing, non-positive
  and infinite values are reported; return checks never fill gaps. Raw vendor
  action flags are inspected separately because adjusted prices can conceal
  discontinuities.
- Exported cohorts can be checked for configured split membership, complete
  context/target windows, label boundaries, true NYSE close timestamps, and
  donor causality/split/ticker/content constraints.
- Corporate-action findings identify each affected cohort row and distinguish
  context crossings from the specific forecast horizons crossing the action.
- Serialized context and target tensors are reconstructed from source prices
  in cohort row order. Metadata is reconstructed from source filings; pooled
  text vectors can be compared with the supplied embedding cache. These checks
  establish consistency, not independent proof of the cache's encoder execution.
- The event loader now rejects missing timestamps, contradictory duplicate
  IDs, and availability before acceptance instead of silently dropping or
  selecting unsafe records. Exact duplicate rows remain deduplicated.

For the team's existing datasets:

```sh
python scripts/audit_data.py \
  --prices data/prices/closes.parquet \
  --raw-prices data/prices/raw.parquet \
  --events data/events/events.parquet \
  --sec-raw data/events/raw/filings \
  --cohort runs/pilot_continued/cohort/examples.parquet \
  --arrays runs/pilot_continued/cohort/arrays.npz \
  --filings runs/pilot_continued/cohort/filings.parquet \
  --config configs/pilot_continued.yaml \
  --out runs/sachit_audit/report.json
```

The cohort arguments read existing artifacts; this command does not score or
overwrite that run. Also supply `--embeddings` with that cohort's
`emb_<encoder-key>.npz` file to reconstruct its pooled text vectors. Omit
optional inputs when unavailable; the report states which checks were run.

## Completed local validation

Following the team's `first_run.md`, a fresh local rebuild downloaded **3,223
sessions for all 50 price tickers** and **1,218 SEC filings for AAPL, MSFT, JPM,
T and HON**, starting in 2014. Fetch manifest hashes were independently checked;
no SEC indexes or primary documents were missing. These are fresh source data,
not a copy of the previously locked experiment artifacts. Data and numeric
model outputs remain ignored and are not included in this change.

| Check | Result |
| --- | --- |
| Full repository tests | **189 passed, 1 skipped** in 22.96 seconds; the skip is the existing unsupported Timestral hidden-state site. |
| Zero-shot validation pilot | Persistence and pinned Timestral-28M, **3 origins × 50 tickers = 150 windows**, under `runs/toy_sachit_pilot_full`. |
| Corrected earnings build | **275 filings**, 220 using linked exhibits and 55 using primary text; Additional linked exhibits fetched for 129 filings. No filing lost for unusable text. |
| Cohort | 272 formed examples; **247** with complete price windows; **244** with eligible donors (103 train, 40 validation, 101 test). |
| Source/tensor audit | **0 errors, 62 review warnings**, with all nine check scopes enabled. |
| Training-only smoke | All three FiLM variants completed **2 epochs**, one seed, using 32 training and 32 validation examples per variant. |

The 62 warnings comprise 26 raw corporate-action flags, 2 large price moves,
and 34 action/window pairs across 28 unique cohort rows. For the two assigned
boundaries, the reconstructed cohort has **5 T contexts** crossing 2022-04-11
and **2 HON contexts** crossing 2026-06-29. None of those seven rows' forward
5/20-session labels crosses the respective boundary; the flagged action is
already within the context. This describes this reconstructed earnings cohort,
not every possible zero-shot origin or the original locked runs.

Independent verification confirmed that T's closing accession is excluded by
the Item 2.02 filter and HON's June 29 row embeds only Exhibit 99.2, with the
cached document hash matching its provenance. The cohort arrays have shapes
`context=(247,260)`, `target=(247,20)`, `z=(247,384)`, and `u=(247,4)`. The audit
reconstructed their values and source filing aggregation successfully.

The training smoke verified the initial no-op, exact event-off behavior,
finite gradients, agreement between cached and uncached execution, and an
unchanged frozen backbone after training. **No test split was scored**, no
protocol was relocked, and neither `runs/pilot` nor `runs/pilot_continued` was
written. The toy runs verify execution; they do not establish forecast-quality
improvements.

Local evidence:

- `runs/toy_sachit_checks/fetch_validation.json`: source counts and named cases.
- `runs/toy_sachit_checks/cohort/audit.json`: build policy and cohort counts.
- `runs/toy_sachit_checks/audit_report.json`: all enabled checks and row-level warnings.
- `runs/toy_sachit_checks/smoke/checks.json`, `fits.csv`, `histories.csv`: training smoke.
- `runs/toy_sachit_checks/pytest.log`: full test result.

The local smoke configuration copies `configs/pilot_continued.yaml` and changes
only `events` to `data/toy_sachit_events/events.parquet` and `raw` to
`data/toy_sachit_events/raw/filings`. Reproduction commands after collecting the
five-ticker source data:

```sh
python scripts/build_earnings.py --config data/toy_sachit_checks.yaml --device cpu --out runs/toy_sachit_checks
python scripts/audit_data.py --prices data/prices/closes.parquet --raw-prices data/prices/raw.parquet --events data/toy_sachit_events/events.parquet --sec-raw data/toy_sachit_events/raw/filings --cohort runs/toy_sachit_checks/cohort/examples.parquet --arrays runs/toy_sachit_checks/cohort/arrays.npz --filings runs/toy_sachit_checks/cohort/filings.parquet --embeddings runs/toy_sachit_checks/cohort/emb_5a251127ef143867.npz --config data/toy_sachit_checks.yaml --out runs/toy_sachit_checks/audit_report.json
python scripts/run_continued.py --config data/toy_sachit_checks.yaml --smoke 32 --train-only --device cpu --out runs/toy_sachit_checks
```

Use a fresh output directory for a new run. Always pass `--train-only` to the
training runner, as required by the team guide.

## Remaining research decisions and limits

1. To check the previously reported results, run the auditor against the exact
   original source snapshots, exported cohort and arrays. Those artifacts were
   not accessible in this checkout or the connected shared sources. The fresh
   rebuild cannot certify their contents retroactively.
2. Keep the target definition explicit. The current pipeline uses the vendor's
   adjusted-close series for each listed ticker; shareholder returns across a spin-off require
   accounting for the distributed security. A retrieval-time adjusted snapshot
   is not a historical point-in-time snapshot. No prices were arbitrarily
   smoothed, scaled or relabelled; the action warnings identify windows to review.
3. Decide whether a future narrower earnings protocol should include historical
   recast disclosures. HON remains eligible under the existing Item 2.02 rule;
   the fix changes its selected document, not its semantic membership.

The audit checks the supplied sources and cache for consistency. It does not
independently authenticate embedding-model execution or establish every public
release's earliest possible availability. These limits and enabled checks are
also explicit in the machine-readable report.
