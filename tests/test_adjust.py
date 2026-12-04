import numpy as np
import pandas as pd
import pytest

from imvf.data.adjust import add_adjusted_returns, detect_adjustments


def _split_stock() -> pd.DataFrame:
    """A stock that does a 2-for-1 split on day 3. NSE publishes prev_close 51 = 102 * 0.5."""
    return pd.DataFrame({
        "symbol": ["S"] * 4,
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"]),
        "close": [100.0, 102.0, 52.0, 53.0],
        "prev_close": [99.0, 100.0, 51.0, 52.0],
    })


def test_split_is_detected_with_correct_factor():
    ev = detect_adjustments(_split_stock(), tolerance=0.0005)
    assert len(ev) == 1
    assert ev.loc[0, "date"] == pd.Timestamp("2020-01-03")
    assert ev.loc[0, "factor"] == pytest.approx(0.5)


def test_returns_and_backward_adjusted_prices():
    out, suspects = add_adjusted_returns(_split_stock())
    assert np.isnan(out.loc[0, "ret"])                       # first day: no earlier close in data
    assert out.loc[2, "ret"] == pytest.approx(52 / 51 - 1)   # split day: true return, not -49%
    # adj_close = actual close on the last day, pre-split closes halved
    assert out["adj_close"].tolist() == pytest.approx([50.0, 51.0, 52.0, 53.0])
    assert suspects.empty


def test_large_move_is_reported_not_dropped():
    df = _split_stock()
    df.loc[3, "close"] = 90.0   # +73% in a day
    out, suspects = add_adjusted_returns(df)
    assert len(out) == 4
    assert suspects["date"].tolist() == [pd.Timestamp("2020-01-06")]


def test_non_positive_price_raises():
    df = _split_stock()
    df.loc[1, "close"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        add_adjusted_returns(df)


def test_stocks_do_not_leak_into_each_other():
    a = _split_stock()
    b = _split_stock().assign(symbol="T", close=[10.0, 11.0, 12.0, 13.0], prev_close=[10.0, 10.0, 11.0, 12.0])
    out, _ = add_adjusted_returns(pd.concat([b, a]))
    first_rows = out.groupby("symbol").head(1)
    assert first_rows["ret"].isna().all()
    assert out[out.symbol == "T"]["adj_close"].tolist() == pytest.approx([10.0, 11.0, 12.0, 13.0])
