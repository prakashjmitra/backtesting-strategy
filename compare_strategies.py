from prototype import (
    annualized_return,
    compute_turnover,
    max_drawdown,
    run_backtest,
    sharpe_ratio,
)


def main() -> None:
    strategies = ("ma_crossover", "mean_reversion")
    slippage_levels = (0.0, 2.0, 10.0, 25.0)

    for strat in strategies:
        print(f"\n=== Strategy: {strat} ===")
        for bps in slippage_levels:
            df = run_backtest(
                csv_path="data/SPY.csv",
                strategy=strat,
                slippage_bps=bps,
                verbose=False,
            )
            gross_sr = sharpe_ratio(df["gross_equity"])
            net_sr = sharpe_ratio(df["net_equity"])
            decay = net_sr - gross_sr
            cost_drag = float(df["gross_equity"].iloc[-1] - df["net_equity"].iloc[-1])
            turnover = compute_turnover(df)
            net_cagr = annualized_return(df["net_equity"])
            net_dd = max_drawdown(df["net_equity"])

            print(
                f"Slip {bps:4.1f} bps | Turnover: {turnover:5.2f}x | "
                f"Gross SR: {gross_sr:5.2f} | Net SR: {net_sr:5.2f} | "
                f"SR Decay: {decay:+5.2f} | Cost Drag: ${cost_drag:7.2f} | "
                f"Net CAGR: {net_cagr:6.2%} | Max DD: {net_dd:7.2%}"
            )


if __name__ == "__main__":
    main()