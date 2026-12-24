"""A claim that has everything right except the year must not be published.

The number check pools the figures of every on-topic passage. That is fine for a
fee, but it let "acquired Globex in 2021" through as soon as any other passage
about the company happened to mention 2021. Dates are now read separately and
checked against the passage that best matches the claim.
"""
import pytest

from claimcheck.agent import ReferenceReviewer, extract_dates
from claimcheck.corpus import Corpus, Doc
from claimcheck.schema import Verdict

PASSAGES = {
    "globex": "Acme acquired Globex in 2013.",
    "office": "Acme opened its Toronto office in March 2021.",
    "growth": "Acme grew its yearly bookings 187% in 2024, 158% in 2025 and 120% in 2026.",
    "robots": "Acme built warehouse robots from 2018 to 2023.",
    "letters": "The Acme mailer has sent 40 letters on its own since 2022.",
}


@pytest.fixture
def reviewer():
    return ReferenceReviewer(Corpus(
        Doc(id=k, text=t, source_url=f"https://example.com/{k}", captured_on="2026-12-23") for k, t in PASSAGES.items()
    ))


@pytest.mark.parametrize("claim, source", [
    ("Acme acquired Globex in 2013.", "globex"),
    ("Acme opened its Toronto office in 2021.", "office"),
    ("Acme opened its Toronto office in March 2021.", "office"),
    ("Acme grew its yearly bookings 158% in 2025.", "growth"),
    ("Acme built warehouse robots from 2018 to 2023.", "robots"),
])
def test_the_right_date_is_supported_and_cited(reviewer, claim, source):
    out = reviewer.review_claim(claim)
    assert out.verdict is Verdict.SUPPORTED
    assert [c.doc_id for c in out.citations] == [source]


@pytest.mark.parametrize("claim, source", [
    ("Acme acquired Globex in 2021.", "globex"),              # 2021 stands in another passage about Acme
    ("Acme opened its Toronto office in 2013.", "office"),
    ("Acme opened its Toronto office in May 2021.", "office"),  # the right year, the wrong month
    ("Acme grew its yearly bookings 187% in 2025.", "growth"),  # both figures are in the source, but not together
    ("Acme built warehouse robots from 2012 to 2023.", "robots"),
])
def test_the_wrong_date_is_contradicted_with_the_source_that_says_so(reviewer, claim, source):
    out = reviewer.review_claim(claim)
    assert out.verdict is Verdict.CONTRADICTED
    assert [c.doc_id for c in out.citations] == [source]


def test_a_year_inside_a_range_is_neither_vouched_for_nor_called_false(reviewer):
    # the source covers 2018 to 2023, so 2020 may well be true. It just isn't stated.
    out = reviewer.review_claim("Acme built warehouse robots in 2020.")
    assert out.verdict is Verdict.UNSUPPORTED
    assert not out.citations


def test_a_count_that_looks_like_a_year_is_still_a_count(reviewer):
    out = reviewer.review_claim("The Acme mailer has sent 2000 letters on its own.")
    assert out.verdict is Verdict.CONTRADICTED


@pytest.mark.parametrize("text, dates", [
    ("in March 2021", {("march", 2021)}),
    ("from 2018 to 2023", {(None, 2018), (None, 2023)}),
    ("2000 people", set()),
    ("2024 sales were strong", {(None, 2024)}),
    ("CA$2021", set()),
    ("2021% of target", set()),
    ("v1.2021", set()),
])
def test_extract_dates(text, dates):
    assert extract_dates(text) == dates
