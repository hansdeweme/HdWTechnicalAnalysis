# HdWTechnicalAnalysis

Reusable technical-analysis functions for market time-series data. The Python
package is named `hdw-ta` and is imported as `hdw_ta`.

Requires Python 3.10 or later, NumPy, and pandas.

## Installation

From the repository root:

```sh
python -m pip install .
```

## Usage

Given a pandas DataFrame `prices` with chronologically sorted, unique indexes
and `high`, `low`, and `close` columns:

```python
from hdw_ta import (
    keltner_channels,
    keltner_reentry_events,
    keltner_long_only_signals,
)

channels = keltner_channels(prices["high"], prices["low"], prices["close"])
events = keltner_reentry_events(
    prices["close"], channels["kc_upper"], channels["kc_lower"]
)
signals = keltner_long_only_signals(
    prices["close"], events["kc_entry"], events["kc_exit"]
)
```

Signals are known after the current candle closes. Signal prices are confirmation
prices and are not guaranteed execution prices.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest
```
