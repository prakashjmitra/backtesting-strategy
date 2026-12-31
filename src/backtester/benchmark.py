from backtester.types import Bar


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