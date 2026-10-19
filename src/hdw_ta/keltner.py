# keltner.py
# Reusable causal Keltner Channel calculations and signals.
# Copyright (c) 2024 - 2026 Hans De Weme
# Licensed under the MIT License (https://opensource.org/licenses/MIT).
# 
# provide reusable TA functions
#
#The functions in this module are deliberately independent of plotting, data acquisition, configuration files, and application state.
# Signal timing
# Keltner re-entry events are causal:
# Entry:
#    The previous close was below the previous lower channel and the
#    current close has returned to or above the current lower channel.
#Exit:
#    The previous close was above the previous upper channel and the current close has returned to or below the current upper channel.
# Signals are therefore known only after the current candle has closed.
# Signal/marker prices are confirmation prices, not guaranteed executable trade prices.
#
from __future__ import annotations
import numpy as np
import pandas as pd

__all__ = [
    "keltner_channels",
    "keltner_reentry_events",
    "keltner_long_only_signals",
]

def _as_float_series(values: pd.Series, name: str) -> pd.Series:
    """Return a float64 Series without modifying the caller's data."""
    if not isinstance(values, pd.Series):
        values = pd.Series(values)
    result = values.copy().astype("float64")
    result.name = name
    return result

def _validate_index(series: pd.Series, name: str) -> None:
    """Validate ordering requirements for causal time-series calculations."""
    if not series.index.is_unique:
        raise ValueError(f"{name} index must be unique")
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be chronologically sorted")

def _require_same_index(reference: pd.Series, other: pd.Series, name: str) -> None:
    """Require exact index equality rather than silently realigning observations."""
    if not reference.index.equals(other.index):
        raise ValueError(f"{name} index must match close index exactly")

def keltner_channels(high: pd.Series, low: pd.Series, close: pd.Series, *, ema_period: int = 20,  atr_period: int = 10, multiplier: float = 2.0, ) -> pd.DataFrame:
    """Calculate Keltner Channel values.
    Parameters: High prices, Low prices, Close prices, Number of observations used for the EMA centre line,
                Number of observations used for the ATR calculation, ATR multiplier used for the upper and lower channels.
    Returns: pandas.DataFrame  Columns:  kc_middle, kc_upper, kc_lower
    Notes: ATR uses an exponentially weighted moving average with  `alpha = 1 / atr_period` and `adjust=False`, preserving the calculation used by the original showcase implementation.
    """
    if not isinstance(ema_period, int) or ema_period <= 0:
        raise ValueError("ema_period must be a positive integer")
    if not isinstance(atr_period, int) or atr_period <= 0:
        raise ValueError("atr_period must be a positive integer")
    if multiplier <= 0:
        raise ValueError("multiplier must be greater than zero")
    high = _as_float_series(high, "high")
    low = _as_float_series(low, "low")
    close = _as_float_series(close, "close")
    _validate_index(close, "close")
    _validate_index(high, "high")
    _validate_index(low, "low")
    _require_same_index(close, high, "high")
    _require_same_index(close, low, "low")
    previous_close = close.shift(1)
    true_range = pd.concat([high - low, (high - previous_close).abs(), (low - previous_close).abs(), ], axis=1,).max(axis=1)
    atr = true_range.ewm(alpha=1 / atr_period, adjust=False, min_periods=atr_period,).mean()
    middle = close.ewm(span=ema_period, adjust=False, min_periods=ema_period,).mean()
    upper = middle + multiplier * atr
    lower = middle - multiplier * atr
    return pd.DataFrame( {"kc_middle": middle, "kc_upper": upper, "kc_lower": lower,}, index=close.index,)

def keltner_reentry_events(close: pd.Series, upper: pd.Series, lower: pd.Series,) -> pd.DataFrame:
    """Generate causal Keltner mean-reversion entry and exit events.
    This function detects events only. It does not maintain trading-position
    state, so consecutive qualifying entry or exit events remain visible.
    Parameters: Close-price Series, Upper Keltner Channel Series, Lower Keltner Channel Series.
    Returns: pandas.DataFrame Integer indicator columns:
        - ``kc_entry``: 1 when price re-enters from below the lower channel.
        - ``kc_exit``: 1 when price re-enters from above the upper channel.
    Notes: No future observation is used. Appending later candles must not change previously calculated event values.
    """
    close = _as_float_series(close, "close")
    upper = _as_float_series(upper, "kc_upper")
    lower = _as_float_series(lower, "kc_lower")
    _validate_index(close, "close")
    _validate_index(upper, "upper")
    _validate_index(lower, "lower")
    _require_same_index(close, upper, "upper")
    _require_same_index(close, lower, "lower")
    previous_close = close.shift(1)
    previous_upper = upper.shift(1)
    previous_lower = lower.shift(1)
    valid = (close.notna() & upper.notna() & lower.notna() & previous_close.notna() & previous_upper.notna() & previous_lower.notna())
    entry_condition = (valid & (previous_close < previous_lower) & (close >= lower) )
    exit_condition  = (valid & (previous_close > previous_upper) & (close <= upper))
    return pd.DataFrame( { "kc_entry": entry_condition.astype("int8"), "kc_exit": exit_condition.astype("int8"), }, index=close.index,)

def keltner_long_only_signals(close: pd.Series, entry_events: pd.Series, exit_events: pd.Series,) -> pd.DataFrame:
    """Apply long-only position state to Keltner entry/exit events.
    State ``0`` Flat. An entry event can create a buy signal.  ``1`` Long. An exit event can create a sell signal.
    Repeated entry events while already long are ignored, and repeated exit events while flat are ignored.
    Parameters: Close-price Series, Boolean or 0/1 entry-event Series, Boolean or 0/1 exit-event Series.
    Returns: pandas.DataFrame
        Columns: '`kc_buy_price`` ``kc_sell_price`` ``kc_signal``
        ``kc_signal`` values are: ``1`` for buy ``-1`` for sell ``0`` otherwise
    """
    close = _as_float_series(close, "close")
    if not isinstance(entry_events, pd.Series):
        entry_events = pd.Series(entry_events, index=close.index)
    if not isinstance(exit_events, pd.Series):
        exit_events = pd.Series(exit_events, index=close.index)
    entry_events = entry_events.copy()
    exit_events = exit_events.copy()
    _validate_index(close, "close")
    _require_same_index(close, entry_events, "entry_events")
    _require_same_index(close, exit_events,  "exit_events")
    buy_price  = pd.Series(np.nan, index=close.index, dtype="float64", name="kc_buy_price",)
    sell_price = pd.Series(np.nan, index=close.index, dtype="float64", name="kc_sell_price",)
    signal     = pd.Series(0,      index=close.index, dtype="int8",    name="kc_signal",)
    position = 0
    for timestamp in close.index:
        price = close.loc[timestamp]
        if pd.isna(price):
            continue
        entry = bool(entry_events.loc[timestamp])
        exit_ = bool(exit_events.loc[timestamp])
        if position == 0 and entry:
            buy_price.loc[timestamp] = price
            signal.loc[timestamp] = 1
            position = 1
        elif position == 1 and exit_:
            sell_price.loc[timestamp] = price
            signal.loc[timestamp] = -1
            position = 0
    return pd.DataFrame({"kc_buy_price": buy_price, "kc_sell_price": sell_price, "kc_signal": signal,}, index=close.index,)