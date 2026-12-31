from pathlib import Path
import pandas as pd
import pytest

from prototype import ma_crossover_signal, run_backtest, Bar


def test_no_lookahead_after_index_200(tmp_path: Path) -> None:
    source_csv = Path("data/SPY.csv")
    if not source_csv.exists():
        pytest.skip("data/SPY.csv not found; run fetch_data.py first")

    base_df = pd.read_csv(source_csv).sort_values("date").reset_index(drop=True)
    cutoff = 200
    assert len(base_df) > cutoff + 10, "Need more than 210 bars to test lookahead"

    # Perturb future open and close prices sharply after cutoff
    perturbed_df = base_df.copy()
    perturbed_df.loc[cutoff + 1 :, "open"] *= 1.50
    perturbed_df.loc[cutoff + 1 :, "close"] *= 0.50

    perturbed_csv = tmp_path / "SPY_perturbed.csv"
    perturbed_df.to_csv(perturbed_csv, index=False)

    base_out = run_backtest(csv_path=str(source_csv))
    pert_out = run_backtest(csv_path=str(perturbed_csv))

    # Prefix up to and including cutoff must match bit-for-bit
    pd.testing.assert_frame_equal(
        base_out.iloc[: cutoff + 1].reset_index(drop=True),
        pert_out.iloc[: cutoff + 1].reset_index(drop=True),
        check_exact=True,
    )

    # Confirm the perturbation actually changed the post-cutoff series
    assert not base_out["net_equity"].iloc[cutoff + 1 :].equals(
        pert_out["net_equity"].iloc[cutoff + 1 :]
    )


def test_signal_function_ignores_future_bars() -> None:
    bars_a = [Bar(date=f"2024-01-{i:02d}", open=100.0 + i, close=100.0 + i) for i in range(1, 80)]
    bars_b = [Bar(date=b.date, open=b.open, close=b.close) for b in bars_a]

    # Mutate bars after index 59
    for b in bars_b[60:]:
        b.open *= 5.0
        b.close *= 0.1

    for idx in range(55, 60):
        assert ma_crossover_signal(bars_a[: idx + 1]) == ma_crossover_signal(bars_b[: idx + 1])