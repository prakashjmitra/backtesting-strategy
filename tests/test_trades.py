from pathlib import Path
import pandas as pd
import pytest

from backtester import run_backtest_with_trades, summarize_trades


def test_round_trip_trade_metrics_on_spy() -> None:
    source_csv = Path("data/SPY.csv")
    if not source_csv.exists():
        pytest.skip("data/SPY.csv not found; run fetch_data.py first")

    equity_df, trades_df = run_backtest_with_trades(
        csv_path=str(source_csv),
        strategy="ma_crossover",
        verbose=False,
    )

    stats = summarize_trades(trades_df)
    assert stats["trade_count"] > 0
    assert 0.0 <= stats["win_rate"] <= 1.0
    assert stats["profit_factor"] >= 0.0
    assert stats["avg_holding_bars"] > 0.0
    assert (trades_df["holding_bars"] >= 0).all()
    assert equity_df["cumulative_cost_drag"].iloc[-1] >= stats["total_cost_drag"] - 1e-6


def test_empty_trades_summary() -> None:
    stats = summarize_trades(pd.DataFrame())
    assert stats["trade_count"] == 0.0
    assert stats["win_rate"] == 0.0
    assert stats["profit_factor"] == 0.0
    assert stats["avg_holding_bars"] == 0.0