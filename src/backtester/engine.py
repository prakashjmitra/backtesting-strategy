from collections import deque
import pandas as pd

from backtester.benchmark import compute_benchmark_equity
from backtester.metrics import (
    compute_turnover,
    print_benchmark_comparison,
    print_metrics,
)
from backtester.strategies import ma_crossover_signal, zscore_mean_reversion_signal
from backtester.types import Bar


def run_backtest(
    csv_path: str = "data/SPY.csv",
    strategy: str = "ma_crossover",
    initial_cash: float = 100_000.0,
    shares_per_order: int = 100,
    fast_window: int = 20,
    slow_window: int = 50,
    z_lookback: int = 20,
    entry_z: float = 1.5,
    exit_z: float = 0.25,
    slippage_bps: float = 2.0,
    commission_per_share: float = 0.005,
    min_commission: float = 1.0,
    verbose: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path).sort_values("date").reset_index(drop=True)
    bars = [Bar(r.date, float(r.open), float(r.close)) for r in df.itertuples(index=False)]

    bench_equity = compute_benchmark_equity(
        bars=bars,
        initial_cash=initial_cash,
        shares_to_buy=shares_per_order,
        slippage_bps=slippage_bps,
        commission_per_share=commission_per_share,
        min_commission=min_commission,
    )

    events: deque[tuple[str, int, object]] = deque()
    pending_order: tuple[str, int] | None = None

    cash = initial_cash
    gross_cash = initial_cash
    shares = 0
    gross_shares = 0
    fills = 0
    history = []

    for i, bar in enumerate(bars):
        bar_notional = 0.0
        events.append(("MARKET", i, bar))
        while events:
            kind, idx, payload = events.popleft()

            if kind == "MARKET":
                if pending_order is not None:
                    events.append(("FILL", idx, (pending_order, payload.open)))
                    pending_order = None

                history_slice = bars[: idx + 1]
                if strategy == "ma_crossover":
                    signal = ma_crossover_signal(
                        history_slice,
                        fast=fast_window,
                        slow=slow_window,
                    )
                elif strategy == "mean_reversion":
                    signal = zscore_mean_reversion_signal(
                        history_slice,
                        lookback=z_lookback,
                        entry_z=entry_z,
                        exit_z=exit_z,
                    )
                else:
                    raise ValueError(f"Unknown strategy: {strategy}")

                if signal == "BUY" and shares == 0:
                    events.append(("SIGNAL", idx, "BUY"))
                elif signal == "SELL" and shares > 0:
                    events.append(("SIGNAL", idx, "SELL"))

            elif kind == "SIGNAL":
                if payload == "BUY" and shares == 0:
                    events.append(("ORDER", idx, ("BUY", shares_per_order)))
                elif payload == "SELL" and shares > 0:
                    events.append(("ORDER", idx, ("SELL", shares)))

            elif kind == "ORDER":
                pending_order = payload  # type: ignore[assignment]

            elif kind == "FILL":
                (side, qty), raw_price = payload  # type: ignore[misc]
                slip = slippage_bps / 10_000.0
                fee = max(min_commission, qty * commission_per_share)

                if side == "BUY":
                    fill_price = raw_price * (1.0 + slip)
                    notional = fill_price * qty
                    if cash >= notional + fee:
                        cash -= notional + fee
                        shares += qty
                        gross_cash -= raw_price * qty
                        gross_shares += qty
                        bar_notional += notional
                        fills += 1
                elif side == "SELL":
                    fill_price = raw_price * (1.0 - slip)
                    proceeds = fill_price * qty
                    if shares >= qty and proceeds > fee:
                        cash += proceeds - fee
                        shares -= qty
                        gross_cash += raw_price * qty
                        gross_shares -= qty
                        bar_notional += proceeds
                        fills += 1

        net_equity = cash + shares * bar.close
        gross_equity = gross_cash + gross_shares * bar.close
        history.append(
            {
                "date": bar.date,
                "shares": shares,
                "traded_notional": bar_notional,
                "gross_equity": gross_equity,
                "net_equity": net_equity,
                "benchmark_equity": bench_equity[i],
            }
        )

    out = pd.DataFrame(history)
    if verbose:
        turnover = compute_turnover(out, initial_cash=initial_cash)
        print(
            f"[{strategy}] Fills: {fills} | Turnover: {turnover:.2f}x | "
            f"Final Gross: ${out['gross_equity'].iloc[-1]:,.2f} | "
            f"Final Net: ${out['net_equity'].iloc[-1]:,.2f} | "
            f"Final Bench: ${out['benchmark_equity'].iloc[-1]:,.2f}"
        )
        print_metrics(out)
        print_benchmark_comparison(out)
    return out