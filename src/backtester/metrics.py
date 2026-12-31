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