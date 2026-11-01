# Honeywell Item 2.02 exhibit trace

This is a source-provenance check, not a return attribution or a finding of timing leakage. No model was trained, no test split was scored, and no locked run was overwritten for this trace.

## Observed source and cohort membership

Honeywell accession **0000773840-26-000084** was accepted on **2026-06-29 at 06:41:22 Eastern**, as shown in its [SEC filing index](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/0000773840-26-000084-index.html). Its report period is June 25; that is not its publication date. The filing qualifies under the repository's non-amended 8-K plus Item 2.02 rule. That rule is an Item 2.02 proxy, not a classifier for newly announced quarterly earnings.

The [primary 8-K](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/hon-20260625.htm) assigns different documents to different disclosures:

| Disclosure | Explicit attachment | Content |
| --- | --- | --- |
| Item 2.02 | [Exhibit 99.2](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/exhibit992-junexwintersupp.htm) | Historical segment financial information recast for Aerospace discontinued operations and Quantinuum deconsolidation. |
| Item 7.01 | [Exhibit 99.1](https://www.sec.gov/Archives/edgar/data/773840/000077384026000084/exhibit991-pressrelease629.htm) | Announcement of completion of the Aerospace spin-off and HON reverse split. |

The old selector preferred EX-99.1 solely by exhibit number. For this filing it therefore selected the Item 7.01 transaction announcement despite Item 2.02 identifying Exhibit 99.2. This is a verified exhibit-selection error. It does not establish that the filing was available too early or that a model's return prediction was caused by this error.

The new selector retains this filing in the same Item 2.02 cohort and selects Exhibit 99.2. Recast disclosures are not excluded by ticker, date, or guessed semantic labels. Whether a narrower research cohort should exclude recasts remains a separate protocol decision.

## Deterministic selection and provenance

Policy constant: `EXHIBIT_SELECTION_POLICY = "item_2_02_references_v1"`.

- Read the primary filing and identify a single substantive Item 2.02 section. Match heading titles to avoid treating a prose reference as a heading. A later reference to another numbered item ends the candidate section conservatively, including an unfamiliar heading.
- Resolve explicit Exhibit 99 references using the current filing's index. Require current-filing attachment language or a direct link to the indexed document. Numeric-only anchor labels constrain the source just like anchors containing the word Exhibit. Links to other accessions or domains do not justify a current-filing match.
- Keep all individually referenced exhibits, in reference order. A broad reference to Exhibit 99 resolves to a sole member of that exhibit family; multiple candidates remain ambiguous. A specific numbered reference never falls back to a different numbered exhibit.
- For missing or ambiguous references, unsupported headings, missing/unreadable linked documents, or unsupported PDF exhibits, retain the existing primary-filing fallback. Never substitute an unrelated first EX-99.1. This may yield less detailed text for unusual filing formats, so fallback reasons are recorded.
- Preserve existing `exhibit`, `primary`, and `missing` source values and the existing `source != "missing"` usability filter. Embedding identity remains the SHA-256 of the final cleaned text.

New `filings.parquet` columns record `selection_policy`, `selection_reason`, `selection_references` (semicolon-separated IDs), `item_2_02_sha256`, `text_reason`, `selected_exhibits` (JSON array of `[kind, href]` pairs), `source_documents` (JSON array of `{kind, href, sha256}` objects for bytes actually used), and `primary_sha256`. Cohort `audit.json` records the policy and counts by selection and text-resolution reason. A fallback can have selected documents but primary-only `source_documents`; the latter identifies what actually supplied the text.

## Actual-byte verification

The genuine SEC primary and both exhibits were fetched read-only into `/tmp/tslm-hon-trace`; the existing two-case cached index was not changed. The index below was already recorded in `data/audit_cases/source_manifest.json`.

| Input or result | SHA-256 |
| --- | --- |
| SEC index | `75cf22cbbd6f72256c7ca372a6deb9fbc5c870f7886ca03e46f7e1ef1b234b91` |
| Primary 8-K bytes | `ccb248a0bdfe1e22119f349b4a0196f30b79cc6b0451fb9930f5ece9c130b695` |
| Exhibit 99.1 bytes, not selected | `194ee773464bdadf5d21c00cf91900cf9dd3afac1565724511e25780281d2b3a` |
| Exhibit 99.2 bytes, selected | `ecdd250566383168af1e2fd200bc3fec9b77de4125f15fdabc1a9681cc5c8609` |
| Normalized Item 2.02 section | `0bde40d66502a308f4a62fa6b1e5f93656586d1872d3d7fe8c82f7eda91cc9c7` |
| Final cleaned Exhibit 99.2 text | `5e5fa85e57c9adcfdc1f633b2824789c132f880d9f6d3685e7ea9936fa228c34` |

Actual helper result: `source="exhibit"`, `selection_reason="explicit_item_2_02_references"`, `selection_references="99.2"`, and **52,795 cleaned characters**. The helper never requested Exhibit 99.1 for this resolution.

## Completed rebuild and validation

The completed online rebuild read **1,218 fresh SEC filings across five tickers**
and selected **275 non-amended Item 2.02 filings**. It resolved explicit linked
exhibits for **220**, fetched additional linked exhibits for 129 filings, and retained
**55** as primary text: 54 had no explicit numbered reference in the bounded
section and one AT&T filing had an unsupported Item 2.02 heading. No filing was
lost for unusable text at the existing 200-character threshold.

The final HON June 29 cohort row selects only EX-99.2, with the raw document
hash matching the table above. The full source/tensor audit passed with zero
errors; corporate-action review warnings remain. See [the main audit report](leakage_audit.md)
for final cohort counts, completed training-only smoke, and limits on what the
fresh reconstruction establishes.

Validation: **31 focused filing/earnings tests passed**. Tests cover the wrong-EX-99.1 case, multiple linked exhibits, generic labels, numeric-only anchors, old-accession and external-domain links, conflicting numbered links, unlinked historical references, unusual later item headings, recast retention, fallback provenance, and missing/PDF/empty exhibit handling. An independent reviewer also verified the numeric-anchor reproduction and ran the combined filing/earnings/audit/artifact checks successfully.

This change does not validate corporate-action total returns, determine whether historical recasts belong in a future narrower earnings protocol, or audit the contents of previously locked embedding tensors. Those are separate checks; old outputs must not be described as rebuilt under this selection policy.
