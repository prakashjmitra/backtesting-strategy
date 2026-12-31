from pathlib import Path
import pandas as pd
import pytest

from backtester import (
    Bar,
    ma_crossover_signal,
    run_backtest,
    zscore_mean_reversion_signal,
)


@pytest.mark.parametrize("strategy", ["ma_crossover", "mean_reversion"])
def test_no_lookahead_after_index_200(tmp_path: Path, strategy: str) -> None:
    source_csv = Path("data/SPY.csv")
    if not source_csv.exists():
        pytest.skip("data/SPY.csv not found; run fetch_data.py first")

    base_df = pd.read_csv(source_csv).sort_values("date").reset_index(drop=True)
    cutoff = 200
    assert len(base_df) > cutoff + 10, "Need more than 210 bars to test lookahead"

    perturbed_df = base_df.copy()
    perturbed_df.loc[cutoff + 1 :, "open"] *= 1.50
    perturbed_df.loc[cutoff + 1 :, "close"] *= 0.50

    perturbed_csv = tmp_path / f"SPY_perturbed_{strategy}.csv"
    perturbed_df.to_csv(perturbed_csv, index=False)

    base_out = run_backtest(csv_path=str(source_csv), strategy=strategy, verbose=False)
    pert_out = run_backtest(csv_path=str(perturbed_csv), strategy=strategy, verbose=False)

    pd.testing.assert_frame_equal(
        base_out.iloc[: cutoff + 1].reset_index(drop=True),
        pert_out.iloc[: cutoff + 1].reset_index(drop=True),
        check_exact=True,
    )

    assert not base_out["net_equity"].iloc[cutoff + 1 :].equals(
        pert_out["net_equity"].iloc[cutoff + 1 :]
    )


@pytest.mark.parametrize(
    "signal_fn,cutoff_idx",
    [
        (ma_crossover_signal, 59),
        (zscore_mean_reversion_signal, 59),
    ],
)
def test_signal_function_ignores_future_bars(signal_fn, cutoff_idx: int) -> None:
    bars_a = [Bar(date=f"2024-01-{i:02d}", open=100.0 + i, close=100.0 + i) for i in range(1, 80)]
    bars_b = [Bar(date=b.date, open=b.open, close=b.close) for b in bars_a]

    for b in bars_b[cutoff_idx + 1 :]:
        b.open *= 5.0
        b.close *= 0.1

    for idx in range(cutoff_idx - 5, cutoff_idx + 1):
        assert signal_fn(bars_a[: idx + 1]) == signal_fn(bars_b[: idx + 1])