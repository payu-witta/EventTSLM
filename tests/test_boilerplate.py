from pipeline.boilerplate import fit_shared, key, sentences, strip

NEWS = "Revenue rose to a record this quarter on strong demand for every product line we sell today."
LEGAL = "This press release contains forward-looking statements."
ABOUT = "Acme makes rockets and anvils for customers worldwide."


def test_sentences_and_key():
    assert sentences("One here.  Two there! Three?") == ["One here.", "Two there!", "Three?"]
    assert key("  Gross   Margin was 38%. ") == "gross margin was 38%."
    assert sentences("Sales in the U.S. rose 5%. Acme Inc. grew. Done.") == ["Sales in the U.S. rose 5%.", "Acme Inc. grew.", "Done."]


def test_own_template_cut():
    texts, stats = strip([("A", 1, f"{NEWS} {ABOUT}"), ("A", 2, f"Sales doubled in every region this quarter, a new high for us. {ABOUT}")])
    assert texts[0] == f"{NEWS} {ABOUT}"
    assert ABOUT not in texts[1]
    assert stats[1]["cut_own"] == len(ABOUT)


def test_changed_numbers_are_kept():
    one = f"{NEWS} Gross margin was 38.2 percent this quarter."
    two = f"{NEWS} Gross margin was 39.1 percent this quarter."
    texts, _ = strip([("A", 1, one), ("A", 2, two)], min_keep=0)
    assert "39.1 percent" in texts[1]
    assert NEWS not in texts[1]


def test_lookback_limit():
    filler = [f"Quarter {q} brought new contracts with several large customers in Europe." for q in range(5)]
    releases = [("A", 0, f"{ABOUT} {NEWS}")] + [("A", q + 1, filler[q]) for q in range(5)] + [("A", 6, f"{ABOUT} {filler[0]} Something new happened.")]
    texts, _ = strip(releases, lookback=4, min_keep=0)
    assert ABOUT in texts[6]
    assert filler[0] in texts[6]


def test_no_peeking_ahead():
    # input order is not time order; the earliest release must stay whole
    texts, stats = strip([("A", 2, f"{NEWS} {ABOUT}"), ("A", 1, f"{NEWS} {ABOUT}")])
    assert texts[1] == f"{NEWS} {ABOUT}"
    assert stats[1]["cut_own"] == 0


def test_other_companies_are_not_own_template():
    texts, stats = strip([("A", 1, f"{NEWS} {ABOUT}"), ("B", 2, f"{NEWS} {ABOUT}")])
    assert texts[1] == f"{NEWS} {ABOUT}"
    assert stats[1]["cut_own"] == 0


def test_shared_cut():
    shared = fit_shared([("A", f"{NEWS} {LEGAL}"), ("B", LEGAL), ("C", LEGAL), ("C", ABOUT)], min_tickers=3)
    assert shared == {key(LEGAL)}
    texts, stats = strip([("D", 1, f"{NEWS} {LEGAL}")], shared=shared)
    assert texts[0] == NEWS
    assert stats[0]["cut_shared"] == len(LEGAL)


def test_fallback_keeps_mostly_boilerplate_release():
    text = f"{LEGAL} {ABOUT} Up."
    texts, stats = strip([("A", 1, text)], shared={key(LEGAL), key(ABOUT)}, min_keep=0.2)
    assert texts[0] == text
    assert stats[0]["fallback"]
    assert stats[0]["chars_after"] == len(text)
