import pandas as pd
import pytest

from pipeline.boilerplate import NB, clean_cohort, key, labeled, sentences, strip
from pipeline.earnings import sha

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
    texts, stats = strip([("A", 2, f"{NEWS} {ABOUT}"), ("A", 1, f"{NEWS} {ABOUT}")])
    assert texts[1] == f"{NEWS} {ABOUT}"
    assert stats[1]["cut_own"] == 0


def test_other_companies_are_not_own_template():
    texts, stats = strip([("A", 1, f"{NEWS} {ABOUT}"), ("B", 2, f"{NEWS} {ABOUT}")])
    assert texts[1] == f"{NEWS} {ABOUT}"
    assert stats[1]["cut_own"] == 0


def test_fallback_keeps_mostly_boilerplate_release():
    text = f"{LEGAL} {ABOUT} Up."
    texts, stats = strip([("A", 1, text), ("A", 2, text)], min_keep=0.2)
    assert texts[1] == text
    assert stats[1]["fallback"]
    assert stats[1]["chars_after"] == len(text)


BP = ["Residual corporate interest expense is included in corporate and other.", "The webcast will be available for replay for two weeks.",
      "All other trademarks are the property of their respective owners.", "Forward-looking statements speak only as of the date they are made."]
NEWSY = ["Revenue rose 12% to $4.1 billion on strong demand.", "Operating margin improved to 21.5% from 19.0% a year ago.",
         "The company raised its full-year outlook for earnings per share.", "Sales in the region fell 3% as orders slowed."]


def nb_rows(tickers):
    rows = [(t, s, 1) for t in tickers for s in BP] + [(t, s, 0) for t in tickers for s in NEWSY]
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def test_labeled_skips_first_releases():
    releases = [("A", q, f"{ABOUT} Quarter {q} sales were strong across every region.") for q in range(3)]
    rows = labeled(releases, lookback=1)
    assert [r[2] for r in rows] == [1, 0, 1, 0]
    assert rows[0] == ("A", ABOUT, 1)


def test_nb_catches_reworded_boilerplate():
    nb = NB(min_companies=2, min_sentences=1).fit(*nb_rows(["A", "B", "C"]))
    p = nb.proba(["Residual corporate interest expense is included in corporate & other.", "Revenue rose 9% to $3.0 billion on strong demand."])
    assert p[0] > 0.7 > p[1]


def test_nb_score_does_not_grow_with_length():
    nb = NB(min_companies=2, min_sentences=1).fit(*nb_rows(["A", "B", "C"]))
    one = "The webcast will be available for replay."
    p = nb.proba([one, " ".join([one] * 5)])
    assert abs(p[0] - p[1]) < 1e-9


def test_nb_vocab_drops_one_company_words():
    t, s, y = nb_rows(["A", "B", "C"])
    nb = NB(min_companies=2, min_sentences=1).fit(t + ["A"], s + ["Acme invented the macintosh."], y + [1])
    vocab = set(nb.cv.get_feature_names_out())
    assert "macintosh" not in vocab and "webcast" in vocab


def test_strip_with_nb_adds_cuts_only():
    nb = NB(min_companies=2, min_sentences=1).fit(*nb_rows(["A", "B", "C"]))
    text = f"{NEWS} The webcast will be available for replay for two weeks after the call."
    plain, s0 = strip([("D", 1, text)])
    texts, s1 = strip([("D", 1, text)], nb=nb, threshold=0.7)
    assert plain[0] == text and s0[0]["cut_nb"] == 0
    assert texts[0] == NEWS and s1[0]["cut_nb"] > 0


def test_nb_never_cuts_a_sentence_with_a_number():
    nb = NB(min_companies=2, min_sentences=1).fit(*nb_rows(["A", "B", "C"]))
    text = f"{NEWS} The webcast will be available for replay for 14 days after the call."
    texts, stats = strip([("D", 1, text)], nb=nb, threshold=0.0)
    assert "replay for 14 days" in texts[0] and NEWS not in texts[0]


def test_nb_rejects_one_class_and_empty_vocab():
    t, s, y = nb_rows(["A", "B", "C"])
    with pytest.raises(ValueError):
        NB(min_companies=2, min_sentences=1).fit(t, s, [1] * len(y))
    with pytest.raises(ValueError):
        NB(min_companies=2, min_sentences=1).fit([], [], [])
    with pytest.raises(ValueError):
        NB(min_companies=9, min_sentences=1).fit(t, s, y)


def cohort(order):
    day = pd.Timestamp("2019-05-01")
    rows = [("A", "2019-04-30 21:00", day, "exhibit", f"{NEWS} {ABOUT}"), ("A", "2019-05-01 11:00", day, "exhibit", f"Sales doubled in every region this quarter, a new high for us. {ABOUT}"),
            ("A", "2019-08-01 11:00", pd.Timestamp("2019-08-01"), "missing", ""), ("B", "2019-05-01 11:00", day, "exhibit", f"{NEWS} {ABOUT}")]
    fl = pd.DataFrame([{"ticker": t, "available_at": pd.Timestamp(a, tz="UTC"), "origin": o, "source": src, "sha": sha(x), "chars": len(x)} for t, a, o, src, x in rows])
    return fl.iloc[order].reset_index(drop=True), {sha(r[4]): r[4] for r in rows}


def test_clean_cohort_rewrites_text_and_hashes():
    fl, texts = cohort([0, 1, 2, 3])
    out, clean, audit = clean_cohort(fl, texts, {"lookback": 4, "min_keep": 0.2}, "2019-11-25")
    assert list(out["raw_sha"]) == list(fl["sha"])
    assert out.at[0, "sha"] == fl.at[0, "sha"] and out.at[2, "sha"] == fl.at[2, "sha"] and out.at[3, "sha"] == fl.at[3, "sha"]
    assert out.at[1, "sha"] != fl.at[1, "sha"]
    assert clean[out.at[1, "sha"]] == "Sales doubled in every region this quarter, a new high for us."
    assert out.at[1, "chars"] == len(clean[out.at[1, "sha"]])
    assert set(clean) == set(out["sha"])
    assert audit["chars_after"] == audit["chars_before"] - len(ABOUT) - 1 and audit["fallback_releases"] == 0
    assert "raw_sha" not in fl


def test_clean_cohort_orders_same_day_filings_by_availability():
    fl, texts = cohort([1, 0, 2, 3])
    out, clean, _ = clean_cohort(fl, texts, {"lookback": 4, "min_keep": 0.2}, "2019-11-25")
    assert clean[out.at[1, "sha"]] == f"{NEWS} {ABOUT}"
    assert ABOUT not in clean[out.at[0, "sha"]]


def test_clean_cohort_trains_nb_on_the_train_period():
    releases = [(t, q, f"{' '.join(BP)} Quarter {q} sales of {t} were strong across every region.") for t in "ABC" for q in range(4)]
    fl = pd.DataFrame([{"ticker": t, "available_at": pd.Timestamp("2019-01-01", tz="UTC") + pd.Timedelta(days=90 * q), "origin": pd.Timestamp("2019-01-02") + pd.Timedelta(days=90 * q), "source": "exhibit", "sha": sha(x), "chars": len(x)} for t, q, x in releases])
    texts = {sha(x): x for _, _, x in releases}
    bp = {"lookback": 1, "min_keep": 0, "nb": {"alpha": 1.0, "min_companies": 2, "min_sentences": 1, "threshold": 0.7}}
    _, _, audit = clean_cohort(fl, texts, bp, "2019-12-31")
    assert audit["settings"] == bp and audit["cut_nb_share"] >= 0
    with pytest.raises(ValueError):
        clean_cohort(fl, texts, bp, "2018-12-31")
