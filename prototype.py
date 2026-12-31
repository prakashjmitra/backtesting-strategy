from collections import deque
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Bar:
    date: str
    open: float
    close: float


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


def compute_turnover(df: pd.DataFrame, initial_cash: float = 100_000.0) -> float:
    """Total traded notional divided by average portfolio equity."""
    if "traded_notional" not in df.columns or df.empty:
        return 0.0
    avg_equity = float(df["net_equity"].mean())
    denom = avg_equity if avg_equity > 0 else initial_cash
    return float(df["traded_notional"].sum() / denom)


def compute_benchmark_equity(
    bars: list[Bar],
    initial_cash: float = 100_000.0,
    shares_to_buy: int = 100,
    slippage_bps: float = 2.0,
    commission_per_share: float = 0.005,
    min_commission: float = 1.0,
) -> list[float]:
    """Buy-and-hold benchmark using the same next-bar open fill and cost rules."""
    cash = initial_cash
    shares = 0
    pending_buy = False
    curve: list[float] = []

    for i, bar in enumerate(bars):
        if pending_buy:
            slip = slippage_bps / 10_000.0
            fill_price = bar.open * (1.0 + slip)
            fee = max(min_commission, shares_to_buy * commission_per_share)
            notional = fill_price * shares_to_buy
            if cash >= notional + fee:
                cash -= notional + fee
                shares += shares_to_buy
            pending_buy = False

        if i == 0 and shares == 0:
            pending_buy = True

        curve.append(cash + shares * bar.close)

    return curve


def annualized_return(equity: pd.Series, periods_per_year: int = 252) -> float:
    eq = equity.dropna().astype(float)
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return 0.0
    years = (len(eq) - 1) / periods_per_year
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0)


def sharpe_ratio(
    equity: pd.Series,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> float:
    returns = equity.astype(float).pct_change().dropna()
    if len(returns) < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    std = float(excess.std(ddof=1))
    if std == 0.0 or np.isnan(std):
        return 0.0
    return float((excess.mean() / std) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    eq = equity.dropna().astype(float)
    if eq.empty:
        return 0.0
    running_peak = eq.cummax()
    drawdowns = (eq - running_peak) / running_peak
    return float(drawdowns.min())


def print_metrics(df: pd.DataFrame, periods_per_year: int = 252) -> None:
    for col in ("gross_equity", "net_equity"):
        cagr = annualized_return(df[col], periods_per_year=periods_per_year)
        sr = sharpe_ratio(df[col], periods_per_year=periods_per_year)
        mdd = max_drawdown(df[col])
        label = col.replace("_equity", "").capitalize()
        print(f"{label:5s} | CAGR: {cagr:7.2%} | Sharpe: {sr:6.2f} | Max DD: {mdd:7.2%}")


def print_benchmark_comparison(df: pd.DataFrame, periods_per_year: int = 252) -> None:
    bench = df["benchmark_equity"].astype(float)
    bench_ret = bench.iloc[-1] / bench.iloc[0] - 1.0
    bench_cagr = annualized_return(bench, periods_per_year=periods_per_year)
    bench_sharpe = sharpe_ratio(bench, periods_per_year=periods_per_year)
    bench_dd = max_drawdown(bench)

    print(
        f"Bench | Total: {bench_ret:7.2%} | CAGR: {bench_cagr:7.2%} | "
        f"Sharpe: {bench_sharpe:6.2f} | Max DD: {bench_dd:7.2%}"
    )

    for col in ("gross_equity", "net_equity"):
        eq = df[col].astype(float)
        ret = eq.iloc[-1] / eq.iloc[0] - 1.0
        cagr = annualized_return(eq, periods_per_year=periods_per_year)
        sr = sharpe_ratio(eq, periods_per_year=periods_per_year)
        dd = max_drawdown(eq)
        label = col.replace("_equity", "").capitalize()
        print(
            f"{label:5s} vs Bench | Rel Ret: {ret - bench_ret:+7.2%} | "
            f"CAGR Diff: {cagr - bench_cagr:+7.2%} | Excess Sharpe: {sr - bench_sharpe:+6.2f} | "
            f"DD Diff (Strat - Bench): {dd - bench_dd:+7.2%}"
        )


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


if __name__ == "__main__":
    run_backtest()