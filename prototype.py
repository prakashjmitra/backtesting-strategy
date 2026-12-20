from collections import deque
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Bar:
    date: str
    open: float
    close: float


def ma_crossover_signal(history_bars: list[Bar], fast: int = 20, slow: int = 50) -> str | None:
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


def run_backtest(
    csv_path: str = "data/SPY.csv",
    initial_cash: float = 100_000.0,
    shares_per_order: int = 100,
    fast_window: int = 20,
    slow_window: int = 50,
    slippage_bps: float = 2.0,
    commission_per_share: float = 0.005,
    min_commission: float = 1.0,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path).sort_values("date").reset_index(drop=True)
    bars = [Bar(r.date, float(r.open), float(r.close)) for r in df.itertuples(index=False)]

    events: deque[tuple[str, int, object]] = deque()
    pending_order: tuple[str, int] | None = None  # (side, qty)

    cash = initial_cash
    gross_cash = initial_cash
    shares = 0
    gross_shares = 0
    fills = 0
    history = []

    for i, bar in enumerate(bars):
        events.append(("MARKET", i, bar))
        while events:
            kind, idx, payload = events.popleft()

            if kind == "MARKET":
                if pending_order is not None:
                    events.append(("FILL", idx, (pending_order, payload.open)))
                    pending_order = None

                signal = ma_crossover_signal(bars[: idx + 1], fast=fast_window, slow=slow_window)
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
                        fills += 1
                elif side == "SELL":
                    fill_price = raw_price * (1.0 - slip)
                    proceeds = fill_price * qty
                    if shares >= qty and proceeds > fee:
                        cash += proceeds - fee
                        shares -= qty
                        gross_cash += raw_price * qty
                        gross_shares -= qty
                        fills += 1

        net_equity = cash + shares * bar.close
        gross_equity = gross_cash + gross_shares * bar.close
        history.append(
            {
                "date": bar.date,
                "shares": shares,
                "gross_equity": gross_equity,
                "net_equity": net_equity,
            }
        )

    out = pd.DataFrame(history)
    print(f"Fills: {fills} | Final Gross: ${out['gross_equity'].iloc[-1]:,.2f} | Final Net: ${out['net_equity'].iloc[-1]:,.2f}")
    print_metrics(out)
    return out


if __name__ == "__main__":
    run_backtest()