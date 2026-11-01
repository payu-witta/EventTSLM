import hashlib

import pytest

from pipeline.filings import earnings_exhibit, earnings_exhibit_selection, earnings_text


HEAD = "Item 2.02. Results of Operations and Financial Condition. "
NEXT = " Item 7.01. Regulation FD Disclosure. "
DOCS = [("8-K", "/primary.htm"), ("EX-99.1", "/one.htm"), ("EX-99.2", "/two.htm")]


def selection(body, docs=DOCS):
    return earnings_exhibit_selection(docs, HEAD + body, "https://www.sec.gov/primary.htm")


def index(docs=DOCS):
    return ('<table summary="Document Format Files"><tr><th>header</th></tr>' + ''.join(
        f'<tr><td>1</td><td>description</td><td><a href="{href}">file</a></td><td>{kind}</td><td>10</td></tr>'
        for kind, href in docs) + '</table>').encode()


def test_item_202_explicit_reference_beats_exhibit_order_and_other_items():
    # A recast remains Item 2.02; an unrelated completion release is Item 7.01.
    body = "Historical segment information is attached as Exhibit 99.2." + NEXT + "Our transaction announcement is Exhibit 99.1."
    result = selection(body)
    assert result["documents"] == [("EX-99.2", "/two.htm")]
    assert result["references"] == ["99.2"]
    assert result["section_sha256"] == hashlib.sha256(". Historical segment information is attached as Exhibit 99.2.".encode()).hexdigest()


def test_ascii_declared_filing_keeps_text_past_its_first_entity():
    primary = ("<?xml version='1.0' encoding='ASCII'?><html><body><p>FORM&#160;8-K</p><p>" + HEAD + "Attached as Exhibit 99.2 is our release.</p></body></html>").encode()
    assert earnings_exhibit_selection(DOCS, primary)["documents"] == [DOCS[2]]


def test_multiple_explicit_exhibits_are_preserved_in_reference_order():
    result = selection("Our release and supplement are attached as Exhibits 99.2 and 99.1.")
    assert result["documents"] == [("EX-99.2", "/two.htm"), ("EX-99.1", "/one.htm")]
    assert earnings_exhibit(DOCS, HEAD + "Attached are Exhibits 99.1 and 99.2.") is None


def test_generic_label_requires_direct_document_link_or_explicit_99_reference():
    docs = [("8-K", "/primary.htm"), ("EX-99", "/one.htm")]
    assert selection('Attached as <a href="one.htm">Exhibit 99.1</a> is our release.', docs)["documents"] == [("EX-99", "/one.htm")]
    assert selection('Attached as Exhibit <a href="one.htm">99.1</a> is our release.', docs)["documents"] == [("EX-99", "/one.htm")]
    assert selection("Attached as Exhibit 99 is our release.", docs)["documents"] == [("EX-99", "/one.htm")]
    assert selection("Attached as Exhibit 99.1 is our release.", docs)["documents"] == []


def test_generic_body_reference_requires_unique_99_family_candidate():
    assert selection("Our release is furnished herewith as Exhibit 99.", DOCS[:2])["documents"] == [DOCS[1]]
    assert selection("Our release is furnished herewith as Exhibit 99.", DOCS)["documents"] == []


def test_current_recast_is_not_rejected_for_describing_previously_reported_results():
    assert selection("The revision of previously reported financial statements is presented in Exhibit 99.2 filed herewith.")["documents"] == [DOCS[2]]
    assert selection("In Exhibit 99.2 to this Current Report on Form 8-K, the Company is furnishing historical metrics.")["documents"] == [DOCS[2]]


@pytest.mark.parametrize("body,docs", [
    ("Attached as Exhibit 99.2 is our release.", DOCS[:2]),
    ("Attached as Exhibit 99.1 is our release.", DOCS + [("EX-99.1", "/other.htm")]),
    ("Attached are Exhibits 99.1 through 99.2.", DOCS),
    ("No numbered exhibit is identified here." + NEXT + "Exhibit 99.1 is unrelated.", DOCS),
    ('See <a href="https://www.sec.gov/older/one.htm">Exhibit 99.1</a> in a prior filing.', DOCS),
    ('Our release is attached as Exhibit <a href="/previous/one.htm">99.1</a>.', DOCS),
    ('Our release is attached as <a href="https://example.com/one.htm">Exhibit 99.1</a>.', DOCS),
    ('Our release is attached as <a href="one.htm">Exhibit 99.2</a>.', DOCS[:2]),
])
def test_unresolved_or_ambiguous_references_never_choose_first_exhibit(body, docs):
    assert selection(body, docs)["documents"] == []


def test_prose_item_reference_does_not_truncate_section_and_numbering_normalizes():
    result = selection("This information is furnished under Item 2.02. Attached as Exhibit 99.01 is the release.")
    assert result["documents"] == [("EX-99.1", "/one.htm")]


def test_unlinked_prior_filing_reference_cannot_select_current_unrelated_exhibit():
    result = selection("Our results are incorporated by reference to Exhibit 99.1 to our Form 8-K filed on May 1, 2024.")
    assert result["documents"] == []
    assert result["reason"] == "unverified_current_filing_reference"


def test_unrecognized_later_item_heading_cannot_bleed_exhibits_into_202():
    result = selection("Our results are described here. Item 7.01. An unusual heading. Attached as Exhibit 99.1 is a different announcement.")
    assert result["documents"] == []
    assert result["reason"] == "no_explicit_exhibit_references"


def test_duplicate_substantive_sections_and_unknown_headings_use_primary():
    text = HEAD + "Attached as Exhibit 99.1 is a release." + NEXT + "Other data. " + HEAD + "Attached as Exhibit 99.2 is another release."
    assert earnings_exhibit_selection(DOCS, text)["reason"] == "ambiguous_item_2_02_section"
    assert earnings_exhibit_selection(DOCS, "Items 2.02 and 7.01. Combined information: Exhibit 99.1.")["documents"] == []


def test_text_helper_preserves_all_linked_documents_and_source_hashes():
    primary = (HEAD + 'Attached as <a href="one.htm">Exhibit 99.1</a> and <a href="two.htm">Exhibit 99.2</a> are our results.').encode()
    contents = {"/one.htm": b"<p>Quarterly release with revenue and earnings.</p>", "/two.htm": b"<p>Supplemental financial tables.</p>"}
    got = earnings_text(index(), primary, "https://www.sec.gov/primary.htm", contents.get, 20)
    assert got["source"] == "exhibit"
    assert got["text"] == "Quarterly release with revenue and earnings.\n\nSupplemental financial tables."
    assert [s["href"] for s in got["source_documents"]] == ["/one.htm", "/two.htm"]
    assert got["source_documents"][1]["sha256"] == hashlib.sha256(contents["/two.htm"]).hexdigest()


@pytest.mark.parametrize("content,reason", [(None, "missing_linked_exhibit"), (b"%PDF-1.7 bytes", "unsupported_linked_exhibit_format"), (b"<html></html>", "empty_linked_exhibit")])
def test_unavailable_linked_document_falls_back_to_primary_with_provenance(content, reason):
    primary = (HEAD + "Our quarterly results and financial tables are attached as Exhibit 99.2.").encode()
    called = []
    def read(href):
        called.append(href)
        return content
    got = earnings_text(index(), primary, "https://www.sec.gov/primary.htm", read, 20)
    assert called == ["/two.htm"]
    assert got["source"] == "primary" and got["text_reason"] == reason
    assert got["source_documents"] == [{"kind": "8-K", "href": "https://www.sec.gov/primary.htm", "sha256": hashlib.sha256(primary).hexdigest()}]


def test_no_primary_does_not_select_an_unverified_exhibit():
    got = earnings_text(index(), b"", "https://www.sec.gov/primary.htm", lambda href: pytest.fail("must not read exhibit"), 20)
    assert got["source"] == "missing" and got["source_documents"] == []
