import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from hdw_ta import (
    keltner_channels,
    keltner_reentry_events,
    keltner_long_only_signals,
)

def _index(size: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01", periods=size, freq="1h",  tz="UTC",)

def test_keltner_channels_constant_price():
    """Constant OHLC data should produce predictable channel values."""
    index = _index(30)
    close = pd.Series(100.0, index=index)
    high = pd.Series(101.0, index=index)
    low = pd.Series(99.0, index=index)
    result = keltner_channels(high, low, close, ema_period=20, atr_period=10, multiplier=2.0,)
    assert list(result.columns) == [
        "kc_middle",
        "kc_upper",
        "kc_lower",
    ]
    assert result.index.equals(index)
    # EMA has a 20-observation warm-up.
    assert result["kc_middle"].iloc[:19].isna().all()
    # Once warm-up is complete:
    # middle = 100
    # true range / ATR = 2
    # upper = 100 + 2 * 2 = 104
    # lower = 100 - 2 * 2 = 96
    valid = result.dropna()
    assert not valid.empty
    assert np.allclose(valid["kc_middle"], 100.0)
    assert np.allclose(valid["kc_upper"], 104.0)
    assert np.allclose(valid["kc_lower"], 96.0)

def test_keltner_channels_do_not_mutate_inputs():
    """Shared TA functions must not modify caller-owned Series."""
    index = _index(30)
    high = pd.Series(np.arange(30) + 101.0, index=index)
    low = pd.Series(np.arange(30) + 99.0, index=index)
    close = pd.Series(np.arange(30) + 100.0, index=index)
    original_high = high.copy(deep=True)
    original_low = low.copy(deep=True)
    original_close = close.copy(deep=True)
    keltner_channels(high, low, close)
    pdt.assert_series_equal(high, original_high)
    pdt.assert_series_equal(low, original_low)
    pdt.assert_series_equal(close, original_close)

def test_keltner_reentry_events_known_example():
    """Entry and exit must occur on the re-entry confirmation candle."""
    index = _index(5)
    close = pd.Series([10.0, 8.0, 9.5, 12.0, 10.5], index=index,)
    lower = pd.Series([9.0, 9.0, 9.0, 9.0, 9.0], index=index,)
    upper = pd.Series([11.0, 11.0, 11.0, 11.0, 11.0],index=index,)
    events = keltner_reentry_events(close, upper, lower)
    expected_entry = pd.Series([0, 0, 1, 0, 0], index=index, dtype="int8", name="kc_entry",)
    expected_exit = pd.Series([0, 0, 0, 0, 1],  index=index, dtype="int8", name="kc_exit",)
    pdt.assert_series_equal(events["kc_entry"], expected_entry)
    pdt.assert_series_equal(events["kc_exit"], expected_exit)

def test_reentry_events_are_causal_prefix_invariant():
    """Future candles must never alter signals already calculated."""
    size = 100
    cutoff = 70
    index = _index(size)
    x = np.arange(size, dtype=float)
    close = pd.Series(100 + np.sin(x / 3.0) * 8 + np.sin(x / 11.0) * 3, index=index,)
    high = close + 1.5
    low = close - 1.5
    full_channels = keltner_channels(high, low, close, ema_period=20, atr_period=10, multiplier=2.0,)
    full_events = keltner_reentry_events(close, full_channels["kc_upper"], full_channels["kc_lower"],)
    prefix_close = close.iloc[:cutoff]
    prefix_high = high.iloc[:cutoff]
    prefix_low = low.iloc[:cutoff]
    prefix_channels = keltner_channels(prefix_high, prefix_low, prefix_close, ema_period=20, atr_period=10, multiplier=2.0,)
    prefix_events = keltner_reentry_events(prefix_close, prefix_channels["kc_upper"], prefix_channels["kc_lower"],)
    # Adding observations after cutoff must not alter earlier channels.
    pdt.assert_frame_equal(full_channels.iloc[:cutoff], prefix_channels, check_exact=False, rtol=1e-12, atol=1e-12,)
    # And, most importantly, must not alter earlier signals.
    pdt.assert_frame_equal(full_events.iloc[:cutoff], prefix_events,)

def test_long_only_state_machine():
    """Repeated entries/exits must be suppressed according to position state."""
    index = _index(6)
    close = pd.Series([100, 101, 102, 103, 104, 105], index=index, dtype="float64",)
    entry = pd.Series([0, 1, 1, 0, 0, 1],index=index, dtype="int8",)
    exit_ = pd.Series([0, 0, 0, 1, 1, 0], index=index, dtype="int8",)
    result = keltner_long_only_signals(close, entry, exit_,)
    expected_signal = pd.Series([0, 1, 0, -1, 0, 1], index=index, dtype="int8", name="kc_signal",)
    pdt.assert_series_equal(result["kc_signal"], expected_signal,)
    assert np.isnan(result["kc_buy_price"].iloc[0])
    assert result["kc_buy_price"].iloc[1] == 101
    assert np.isnan(result["kc_buy_price"].iloc[2])
    assert result["kc_sell_price"].iloc[3] == 103
    assert np.isnan(result["kc_sell_price"].iloc[4])
    assert result["kc_buy_price"].iloc[5] == 105


@pytest.mark.parametrize(
    "ema_period, atr_period, multiplier",
    [
        (0, 10, 2.0),
        (-1, 10, 2.0),
        (20, 0, 2.0),
        (20, -1, 2.0),
        (20, 10, 0.0),
        (20, 10, -1.0),
    ],
)
def test_invalid_channel_parameters_raise(
    ema_period,
    atr_period,
    multiplier,
):
    index = _index(30)

    close = pd.Series(100.0, index=index)
    high = close + 1
    low = close - 1

    with pytest.raises(ValueError):
        keltner_channels(
            high,
            low,
            close,
            ema_period=ema_period,
            atr_period=atr_period,
            multiplier=multiplier,
        )


def test_unsorted_index_is_rejected():
    index = _index(5)

    close = pd.Series(
        [10, 11, 12, 13, 14],
        index=index,
        dtype="float64",
    )

    close = close.iloc[::-1]

    upper = close + 1
    lower = close - 1

    with pytest.raises(
        ValueError,
        match="chronologically sorted",
    ):
        keltner_reentry_events(
            close,
            upper,
            lower,
        )


def test_duplicate_index_is_rejected():
    index = pd.DatetimeIndex(
        [
            "2026-01-01 00:00:00+00:00",
            "2026-01-01 01:00:00+00:00",
            "2026-01-01 01:00:00+00:00",
        ]
    )

    close = pd.Series(
        [10.0, 11.0, 12.0],
        index=index,
    )
    upper = close + 1
    lower = close - 1

    with pytest.raises(
        ValueError,
        match="index must be unique",
    ):
        keltner_reentry_events(
            close,
            upper,
            lower,
        )


def test_mismatched_indexes_are_rejected():
    close_index = _index(5)
    channel_index = pd.date_range(
        "2026-01-02",
        periods=5,
        freq="1h",
        tz="UTC",
    )

    close = pd.Series(
        [10, 11, 12, 13, 14],
        index=close_index,
        dtype="float64",
    )

    upper = pd.Series(
        15.0,
        index=channel_index,
    )
    lower = pd.Series(
        5.0,
        index=channel_index,
    )

    with pytest.raises(
        ValueError,
        match="index must match close index exactly",
    ):
        keltner_reentry_events(
            close,
            upper,
            lower,
        )