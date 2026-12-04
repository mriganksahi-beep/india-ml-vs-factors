"""Membership must be point-in-time: a stock is in the universe only while it was in the index."""
import pandas as pd
import pytest

from imvf.data.membership import EVENT_COLUMNS, reconstruct

ANCHOR_DATE = "2020-12-31"
ANCHOR = [f"S{i:03d}" for i in range(500)]   # today's list: S000..S499


def _events(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    ev = pd.DataFrame(rows, columns=["effective_date", "symbol", "action"])
    ev["effective_date"] = pd.to_datetime(ev["effective_date"])
    for c in EVENT_COLUMNS:
        if c not in ev:
            ev[c] = "https://example.invalid/release.pdf" if c == "source_url" else ""
    return ev[EVENT_COLUMNS]


# DROPPED was a member until it was replaced by S499 effective 2018-03-29,
# then left; S499 has been a member since.
EVENTS = _events([("2018-03-29", "S499", "include"), ("2018-03-29", "DROPPED", "exclude")])


def test_stock_that_left_the_index_is_in_the_past_universe():
    m = reconstruct(ANCHOR, ANCHOR_DATE, EVENTS, coverage_start="2010-01-01")
    before = m.members_on("2017-06-30")
    after = m.members_on("2019-06-28")
    assert "DROPPED" in before and "S499" not in before
    assert "S499" in after and "DROPPED" not in after
    assert len(before) == len(after) == 500


def test_change_takes_effect_exactly_on_effective_date():
    m = reconstruct(ANCHOR, ANCHOR_DATE, EVENTS, coverage_start="2010-01-01")
    assert "DROPPED" in m.members_on("2018-03-28")      # last day as member: E-1
    assert "S499" not in m.members_on("2018-03-28")     # not yet included
    assert "S499" in m.members_on("2018-03-29")
    assert "DROPPED" not in m.members_on("2018-03-29")


def test_mask_agrees_with_members_on():
    m = reconstruct(ANCHOR, ANCHOR_DATE, EVENTS, coverage_start="2010-01-01")
    days = pd.to_datetime(["2017-06-30", "2018-03-28", "2018-03-29", "2020-06-30"])
    panel = pd.DataFrame([(d, s) for d in days for s in ["DROPPED", "S499", "S000", "NEVER"]],
                         columns=["date", "stock_id"])
    mask = m.mask(panel)
    for (d, s), is_member in zip(panel[["date", "stock_id"]].itertuples(index=False), mask):
        assert is_member == (s in m.members_on(d)), (d, s)


def test_inclusion_of_non_member_raises():
    bad = _events([("2018-03-29", "GHOST", "include"), ("2018-03-29", "DROPPED", "exclude")])
    with pytest.raises(ValueError, match="GHOST included"):
        reconstruct(ANCHOR, ANCHOR_DATE, bad, coverage_start="2010-01-01")


def test_unbalanced_events_break_size_check():
    lopsided = _events([("2018-03-29", f"S{i:03d}", "include") for i in range(10)])
    with pytest.raises(ValueError, match="index size"):
        reconstruct(ANCHOR, ANCHOR_DATE, lopsided, coverage_start="2010-01-01")


def test_dates_outside_reconstruction_raise():
    m = reconstruct(ANCHOR, ANCHOR_DATE, EVENTS, coverage_start="2010-01-01")
    with pytest.raises(ValueError, match="outside"):
        m.members_on("2009-12-31")
    with pytest.raises(ValueError, match="outside"):
        m.members_on("2021-01-04")
