import numpy as np
import pandas as pd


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


def compute_turnover(df: pd.DataFrame, initial_cash: float = 100_000.0) -> float:
    """Total traded notional divided by average portfolio equity."""
    if "traded_notional" not in df.columns or df.empty:
        return 0.0
    avg_equity = float(df["net_equity"].mean())
    denom = avg_equity if avg_equity > 0 else initial_cash
    return float(df["traded_notional"].sum() / denom)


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
def summarize_trades(trades_df: pd.DataFrame) -> dict[str, float]:
    """Summarize completed round-trip trades with win rate, profit factor, and holding period."""
    if trades_df is None or trades_df.empty:
        return {
            "trade_count": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_holding_bars": 0.0,
            "total_gross_pnl": 0.0,
            "total_net_pnl": 0.0,
            "total_cost_drag": 0.0,
        }

    net_pnl = trades_df["net_pnl"].astype(float)
    gross_pnl = trades_df["gross_pnl"].astype(float)
    cost_drag = trades_df["cost_drag"].astype(float)

    wins = net_pnl[net_pnl > 0.0]
    losses = net_pnl[net_pnl < 0.0]

    gross_wins = float(wins.sum()) if not wins.empty else 0.0
    gross_losses = float(losses.abs().sum()) if not losses.empty else 0.0

    if gross_losses > 0.0:
        profit_factor = gross_wins / gross_losses
    elif gross_wins > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    return {
        "trade_count": float(len(trades_df)),
        "win_rate": float((net_pnl > 0.0).mean()),
        "profit_factor": float(profit_factor),
        "avg_holding_bars": float(trades_df["holding_bars"].astype(float).mean()),
        "total_gross_pnl": float(gross_pnl.sum()),
        "total_net_pnl": float(net_pnl.sum()),
        "total_cost_drag": float(cost_drag.sum()),
    }


def print_trade_summary(trades_df: pd.DataFrame) -> None:
    stats = summarize_trades(trades_df)
    pf_display = "inf" if np.isinf(stats["profit_factor"]) else f"{stats['profit_factor']:.2f}"
    print(
        f"Trades: {int(stats['trade_count'])} | "
        f"Win Rate: {stats['win_rate']:6.2%} | "
        f"Profit Factor: {pf_display:>5s} | "
        f"Avg Hold: {stats['avg_holding_bars']:5.1f} bars | "
        f"Net PnL: ${stats['total_net_pnl']:9.2f} | "
        f"Drag: ${stats['total_cost_drag']:7.2f}"
    )