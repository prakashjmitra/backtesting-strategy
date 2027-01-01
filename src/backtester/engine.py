from collections import deque
import math
import pandas as pd

from backtester.benchmark import compute_benchmark_equity
from backtester.metrics import (
    compute_turnover,
    print_benchmark_comparison,
    print_metrics,
    print_trade_summary,
)
from backtester.strategies import ma_crossover_signal, zscore_mean_reversion_signal
from backtester.types import Bar


def _bars_from_df(df: pd.DataFrame) -> list[Bar]:
    has_volume = "volume" in df.columns
    bars: list[Bar] = []
    for r in df.itertuples(index=False):
        vol = None
        if has_volume:
            raw_vol = getattr(r, "volume")
            if pd.notna(raw_vol):
                vol = float(raw_vol)
        bars.append(Bar(r.date, float(r.open), float(r.close), volume=vol))
    return bars


def _effective_slippage(
    slippage_bps: float,
    impact_bps: float,
    fill_qty: int,
    bar_volume: float | None,
) -> float:
    """Return fractional slippage combining fixed bps and optional sqrt market impact."""
    base = slippage_bps
    if impact_bps > 0.0 and bar_volume is not None and bar_volume > 0.0 and fill_qty > 0:
        base += impact_bps * math.sqrt(fill_qty / bar_volume)
    return base / 10_000.0


def run_backtest_with_trades(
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
    impact_bps: float = 0.0,
    commission_per_share: float = 0.005,
    min_commission: float = 1.0,
    max_participation: float | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if slippage_bps < 0.0:
        raise ValueError("slippage_bps must be >= 0.0")
    if impact_bps < 0.0:
        raise ValueError("impact_bps must be >= 0.0")
    if max_participation is not None and not (0.0 < max_participation <= 1.0):
        raise ValueError("max_participation must be in (0.0, 1.0] or None")
    if shares_per_order <= 0:
        raise ValueError("shares_per_order must be > 0")

    df = pd.read_csv(csv_path).sort_values("date").reset_index(drop=True)
    bars = _bars_from_df(df)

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

    # Single canonical position/cash ledger
    cash = initial_cash
    shares = 0
    fills = 0
    cumulative_cost_drag = 0.0
    history = []

    # FIFO open lots for round-trip trade attribution
    open_lots: deque[dict[str, object]] = deque()
    closed_trades: list[dict[str, object]] = []

    for i, bar in enumerate(bars):
        bar_notional = 0.0
        bar_cost_drag = 0.0
        events.append(("MARKET", i, bar))

        while events:
            kind, idx, payload = events.popleft()

            if kind == "MARKET":
                if pending_order is not None:
                    events.append(("FILL", idx, (pending_order, payload)))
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

                if pending_order is None:
                    if signal == "BUY" and shares == 0:
                        events.append(("SIGNAL", idx, "BUY"))
                    elif signal == "SELL" and shares > 0:
                        events.append(("SIGNAL", idx, "SELL"))

            elif kind == "SIGNAL":
                if pending_order is None:
                    if payload == "BUY" and shares == 0:
                        events.append(("ORDER", idx, ("BUY", shares_per_order)))
                    elif payload == "SELL" and shares > 0:
                        events.append(("ORDER", idx, ("SELL", shares)))

            elif kind == "ORDER":
                pending_order = payload  # type: ignore[assignment]

            elif kind == "FILL":
                (side, qty), fill_bar = payload  # type: ignore[misc]
                raw_price = fill_bar.open

                allowed_qty = qty
                if max_participation is not None and fill_bar.volume is not None:
                    cap = max(0, math.floor(fill_bar.volume * max_participation))
                    allowed_qty = min(allowed_qty, cap)

                if side == "BUY":
                    base_price = raw_price * (1.0 + slippage_bps / 10_000.0)
                    unit_cost = base_price + commission_per_share
                    max_affordable = min(qty, int(cash // unit_cost)) if unit_cost > 0 else 0
                    fill_qty = min(allowed_qty, max_affordable)

                    slip = 0.0
                    fill_price = raw_price
                    fee = 0.0
                    notional = 0.0

                    while fill_qty > 0:
                        slip = _effective_slippage(
                            slippage_bps=slippage_bps,
                            impact_bps=impact_bps,
                            fill_qty=fill_qty,
                            bar_volume=fill_bar.volume,
                        )
                        fill_price = raw_price * (1.0 + slip)
                        fee = max(min_commission, fill_qty * commission_per_share)
                        notional = fill_price * fill_qty
                        if cash >= notional + fee:
                            break
                        fill_qty -= 1

                    if fill_qty > 0:
                        cash -= notional + fee
                        shares += fill_qty
                        slip_cost = (fill_price - raw_price) * fill_qty
                        trade_drag = slip_cost + fee
                        cumulative_cost_drag += trade_drag
                        bar_cost_drag += trade_drag
                        bar_notional += notional
                        fills += 1

                        open_lots.append(
                            {
                                "entry_idx": idx,
                                "entry_date": fill_bar.date,
                                "qty": fill_qty,
                                "entry_raw_price": raw_price,
                                "entry_fill_price": fill_price,
                                "entry_fee": fee,
                                "entry_slip_cost": slip_cost,
                            }
                        )

                        rem = qty - fill_qty
                        if rem > 0:
                            pending_order = ("BUY", rem)
                    else:
                        pending_order = ("BUY", qty)

                elif side == "SELL":
                    fill_qty = min(allowed_qty, shares)
                    if fill_qty > 0:
                        slip = _effective_slippage(
                            slippage_bps=slippage_bps,
                            impact_bps=impact_bps,
                            fill_qty=fill_qty,
                            bar_volume=fill_bar.volume,
                        )
                        fill_price = raw_price * (1.0 - slip)
                        fee = max(min_commission, fill_qty * commission_per_share)
                        proceeds = fill_price * fill_qty

                        if proceeds > fee:
                            cash += proceeds - fee
                            shares -= fill_qty
                            slip_cost = (raw_price - fill_price) * fill_qty
                            trade_drag = slip_cost + fee
                            cumulative_cost_drag += trade_drag
                            bar_cost_drag += trade_drag
                            bar_notional += proceeds
                            fills += 1

                            remaining = fill_qty
                            while remaining > 0 and open_lots:
                                lot = open_lots[0]
                                lot_qty = int(lot["qty"])
                                matched = min(remaining, lot_qty)
                                share_frac = matched / fill_qty

                                matched_exit_fee = fee * share_frac
                                matched_exit_slip = slip_cost * share_frac
                                matched_entry_fee = float(lot["entry_fee"]) * (matched / lot_qty)
                                matched_entry_slip = float(lot["entry_slip_cost"]) * (matched / lot_qty)

                                entry_raw = float(lot["entry_raw_price"])
                                entry_fill = float(lot["entry_fill_price"])

                                gross_pnl = (raw_price - entry_raw) * matched
                                lot_cost_drag = (
                                    matched_entry_fee
                                    + matched_entry_slip
                                    + matched_exit_fee
                                    + matched_exit_slip
                                )
                                net_pnl = (
                                    (fill_price - entry_fill) * matched
                                    - matched_entry_fee
                                    - matched_exit_fee
                                )
                                cost_basis = entry_fill * matched + matched_entry_fee

                                closed_trades.append(
                                    {
                                        "entry_idx": int(lot["entry_idx"]),
                                        "exit_idx": idx,
                                        "entry_date": lot["entry_date"],
                                        "exit_date": fill_bar.date,
                                        "holding_bars": idx - int(lot["entry_idx"]),
                                        "shares": matched,
                                        "entry_price": entry_fill,
                                        "exit_price": fill_price,
                                        "gross_pnl": gross_pnl,
                                        "net_pnl": net_pnl,
                                        "cost_drag": lot_cost_drag,
                                        "return_pct": net_pnl / cost_basis if cost_basis > 0 else 0.0,
                                    }
                                )

                                remaining -= matched
                                if matched == lot_qty:
                                    open_lots.popleft()
                                else:
                                    lot["qty"] = lot_qty - matched
                                    lot["entry_fee"] = float(lot["entry_fee"]) - matched_entry_fee
                                    lot["entry_slip_cost"] = float(lot["entry_slip_cost"]) - matched_entry_slip

                            rem = qty - fill_qty
                            if rem > 0:
                                pending_order = ("SELL", rem)
                        else:
                            pending_order = ("SELL", qty)
                    else:
                        pending_order = ("SELL", qty)

        net_equity = cash + shares * bar.close
        gross_equity = net_equity + cumulative_cost_drag
        history.append(
            {
                "date": bar.date,
                "shares": shares,
                "pending_qty": pending_order[1] if pending_order is not None else 0,
                "traded_notional": bar_notional,
                "cost_drag": bar_cost_drag,
                "cumulative_cost_drag": cumulative_cost_drag,
                "gross_equity": gross_equity,
                "net_equity": net_equity,
                "benchmark_equity": bench_equity[i],
            }
        )

    out = pd.DataFrame(history)
    trades_df = pd.DataFrame(closed_trades)

    if verbose:
        turnover = compute_turnover(out, initial_cash=initial_cash)
        print(
            f"[{strategy}] Fills: {fills} | Turnover: {turnover:.2f}x | "
            f"Final Gross: ${out['gross_equity'].iloc[-1]:,.2f} | "
            f"Final Net: ${out['net_equity'].iloc[-1]:,.2f} | "
            f"Final Bench: ${out['benchmark_equity'].iloc[-1]:,.2f}"
        )
        print_metrics(out)
        print_trade_summary(trades_df)
        print_benchmark_comparison(out)

    return out, trades_df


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
    impact_bps: float = 0.0,
    commission_per_share: float = 0.005,
    min_commission: float = 1.0,
    max_participation: float | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    out, _ = run_backtest_with_trades(
        csv_path=csv_path,
        strategy=strategy,
        initial_cash=initial_cash,
        shares_per_order=shares_per_order,
        fast_window=fast_window,
        slow_window=slow_window,
        z_lookback=z_lookback,
        entry_z=entry_z,
        exit_z=exit_z,
        slippage_bps=slippage_bps,
        impact_bps=impact_bps,
        commission_per_share=commission_per_share,
        min_commission=min_commission,
        max_participation=max_participation,
        verbose=verbose,
    )
    return out