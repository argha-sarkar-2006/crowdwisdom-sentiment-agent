"""Support / resistance levels from recent price action."""

import pandas as pd


def support_resistance(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Per ticker: classic floor-trader pivots from the last bar, plus the
    lowest low / highest high of the last `window` bars as swing levels."""
    rows = []
    for ticker, g in prices.sort_values("date").groupby("ticker"):
        last = g.iloc[-1]
        recent = g.tail(window)
        pivot = (last["high"] + last["low"] + last["close"]) / 3
        rows.append({
            "ticker": ticker,
            "pivot": pivot,
            "support_1": 2 * pivot - last["high"],
            "resistance_1": 2 * pivot - last["low"],
            "swing_support": recent["low"].min(),
            "swing_resistance": recent["high"].max(),
        })
    return pd.DataFrame(rows)
