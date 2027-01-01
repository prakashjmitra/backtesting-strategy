from pathlib import Path
import pandas as pd
import pytest

from backtester import run_backtest, run_backtest_with_trades


def _write_ohlcv(
    csv_path: Path,
    prices: list[tuple[float, float]],
    volumes: list[float],
) -> None:
    dates = pd.bdate_range("2023-01-02", periods=len(prices)).strftime("%Y-%m-%d").tolist()
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [p[0] for p in prices],
            "close": [p[1] for p in prices],
            "volume": volumes,
        }
    )
    df.to_csv(csv_path, index=False)


def _crossover_prices(n: int = 80) -> list[tuple[float, float]]:
    """Produce a dip followed by a rally so 20/50 MA crosses upward, then a drop to exit."""
    prices: list[tuple[float, float]] = []
    for i in range(n):
        if i < 52:
            c = 200.0 - i * 0.8
        elif i < 64:
            c = 158.4 + (i - 52) * 6.5
        else:
            c = 236.4 - (i - 64) * 5.5
        o = c * 0.998
        prices.append((o, c))
    return prices


def test_partial_fill_rolls_remaining_shares_across_bars(tmp_path: Path) -> None:
    prices = _crossover_prices(80)
    # 5% of 800 shares = 40 shares/bar, so a 100-share order takes 3 bars to fill completely.
    volumes = [50_000.0] * len(prices)
    csv_path = tmp_path / "capped_volume.csv"
    _write_ohlcv(csv_path, prices, volumes)

    # Inject low volume on the first fill bar and subsequent bars around the crossover window.
    df = pd.read_csv(csv_path)
    df["volume"] = 10_000.0
    df.loc[53:68, "volume"] = 800.0  # floor(800 * 0.05) = 40 shares/bar
    df.to_csv(csv_path, index=False)

    equity_df, trades_df = run_backtest_with_trades(
        csv_path=str(csv_path),
        strategy="ma_crossover",
        shares_per_order=100,
        max_participation=0.05,
        slippage_bps=2.0,
        verbose=False,
    )

    assert (equity_df["pending_qty"] > 0).any(), "Expected partial order rollover to be recorded"
    assert equity_df["shares"].max() == 100
    total_accounted = int(trades_df["shares"].sum() if not trades_df.empty else 0) + int(
        equity_df["shares"].iloc[-1]
    )
    assert total_accounted == 100


def test_zero_volume_rolls_order_until_liquidity_returns(tmp_path: Path) -> None:
    prices = _crossover_prices(90)
    dates = pd.bdate_range("2023-01-02", periods=len(prices)).strftime("%Y-%m-%d")
    base_df = pd.DataFrame(
        {
            "date": dates,
            "open": [p[0] for p in prices],
            "close": [p[1] for p in prices],
            "volume": [100_000.0] * len(prices),
        }
    )
    base_csv = tmp_path / "base_vol.csv"
    base_df.to_csv(base_csv, index=False)

    baseline_df, _ = run_backtest_with_trades(
        csv_path=str(base_csv),
        strategy="ma_crossover",
        shares_per_order=100,
        max_participation=None,
        slippage_bps=0.0,
        verbose=False,
    )
    entry_candidates = baseline_df.index[baseline_df["shares"] > 0].tolist()
    assert entry_candidates, "Expected baseline strategy to enter a position"
    entry_idx = entry_candidates[0]

    zero_df = base_df.copy()
    zero_df.loc[entry_idx : entry_idx + 3, "volume"] = 0.0
    zero_csv = tmp_path / "zero_vol.csv"
    zero_df.to_csv(zero_csv, index=False)

    equity_df, _ = run_backtest_with_trades(
        csv_path=str(zero_csv),
        strategy="ma_crossover",
        shares_per_order=100,
        max_participation=0.05,
        slippage_bps=0.0,
        verbose=False,
    )

    zero_slice = equity_df.loc[entry_idx : entry_idx + 3]
    assert (zero_slice["pending_qty"] > 0).any(), "Expected order to roll on zero-volume bars"
    assert (zero_slice["traded_notional"] == 0.0).all()
    assert (equity_df["shares"] == 100).any(), "Order should eventually fill once volume returns"
@pytest.mark.parametrize("strategy", ["ma_crossover", "mean_reversion"])
@pytest.mark.parametrize("max_participation", [0.05, 0.25, 1.0])
@pytest.mark.parametrize("slippage_bps", [0.0, 2.0, 10.0, 25.0])
def test_gross_equals_net_plus_drag_with_participation_cap(
    strategy: str,
    max_participation: float,
    slippage_bps: float,
) -> None:
    source_csv = Path("data/SPY.csv")
    if not source_csv.exists():
        pytest.skip("data/SPY.csv not found; run fetch_data.py first")

    out = run_backtest(
        csv_path=str(source_csv),
        strategy=strategy,
        shares_per_order=100,
        slippage_bps=slippage_bps,
        max_participation=max_participation,
        verbose=False,
    )

    pd.testing.assert_series_equal(
        out["gross_equity"],
        out["net_equity"] + out["cumulative_cost_drag"],
        check_names=False,
        rtol=1e-12,
        atol=1e-9,
    )
    assert (out["cumulative_cost_drag"].diff().fillna(0.0) >= 0.0).all()
    assert (out["pending_qty"] >= 0).all()


@pytest.mark.parametrize("bad_participation", [0.0, -0.1, 1.5])
def test_invalid_max_participation_raises(tmp_path: Path, bad_participation: float) -> None:
    prices = _crossover_prices(60)
    csv_path = tmp_path / "bars.csv"
    _write_ohlcv(csv_path, prices, [10_000.0] * len(prices))

    with pytest.raises(ValueError, match="max_participation"):
        run_backtest(
            csv_path=str(csv_path),
            max_participation=bad_participation,
            verbose=False,
        )
def test_market_impact_increases_cost_drag(tmp_path: Path) -> None:
    prices = _crossover_prices(80)
    csv_path = tmp_path / "impact_bars.csv"
    _write_ohlcv(csv_path, prices, [2_000.0] * len(prices))

    flat_out = run_backtest(
        csv_path=str(csv_path),
        strategy="ma_crossover",
        shares_per_order=100,
        slippage_bps=2.0,
        impact_bps=0.0,
        verbose=False,
    )
    impact_out = run_backtest(
        csv_path=str(csv_path),
        strategy="ma_crossover",
        shares_per_order=100,
        slippage_bps=2.0,
        impact_bps=50.0,
        verbose=False,
    )

    assert impact_out["cumulative_cost_drag"].iloc[-1] > flat_out["cumulative_cost_drag"].iloc[-1]
    pd.testing.assert_series_equal(
        impact_out["gross_equity"],
        impact_out["net_equity"] + impact_out["cumulative_cost_drag"],
        check_names=False,
        rtol=1e-12,
        atol=1e-9,
    )