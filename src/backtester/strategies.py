import numpy as np

from backtester.types import Bar


def ma_crossover_signal(
    history_bars: list[Bar],
    fast: int = 20,
    slow: int = 50,
) -> str | None:
    """Point-in-time MA crossover using only bars up to current index i."""
    if len(history_bars) < slow + 1:
        return None

    closes = np.array([b.close for b in history_bars], dtype=float)
    prev_fast = closes[-fast - 1 : -1].mean()
    prev_slow = closes[-slow - 1 : -1].mean()
    curr_fast = closes[-fast:].mean()
    curr_slow = closes[-slow:].mean()

    if prev_fast <= prev_slow and curr_fast > curr_slow:
        return "BUY"
    if prev_fast >= prev_slow and curr_fast < curr_slow:
        return "SELL"
    return None


def zscore_mean_reversion_signal(
    history_bars: list[Bar],
    lookback: int = 20,
    entry_z: float = 1.5,
    exit_z: float = 0.25,
) -> str | None:
    """Point-in-time short-term z-score mean-reversion signal on close prices."""
    if len(history_bars) < lookback:
        return None

    closes = np.array([b.close for b in history_bars[-lookback:]], dtype=float)
    mean = float(closes.mean())
    std = float(closes.std(ddof=1))
    if std == 0.0 or np.isnan(std):
        return None

    z = (closes[-1] - mean) / std
    if z <= -entry_z:
        return "BUY"
    if z >= exit_z:
        return "SELL"
    return None