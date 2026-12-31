from prototype import (
    annualized_return,
    max_drawdown,
    run_backtest,
    sharpe_ratio,
)


def main() -> None:
    print("=== Baseline Run (20/50 MA Crossover, 2.0 bps Slippage) ===")
    run_backtest(
        csv_path="data/SPY.csv",
        initial_cash=100_000.0,
        shares_per_order=100,
        fast_window=20,
        slow_window=50,
        slippage_bps=2.0,
        commission_per_share=0.005,
        min_commission=1.0,
        verbose=True,
    )

    print("\n=== Slippage Sensitivity Sweep ===")
    for bps in (0.0, 2.0, 10.0, 25.0):
        df = run_backtest(
            csv_path="data/SPY.csv",
            slippage_bps=bps,
            verbose=False,
        )
        gross_sr = sharpe_ratio(df["gross_equity"])
        net_sr = sharpe_ratio(df["net_equity"])
        net_cagr = annualized_return(df["net_equity"])
        net_dd = max_drawdown(df["net_equity"])
        print(
            f"Slippage {bps:4.1f} bps | Final Net: ${df['net_equity'].iloc[-1]:,.2f} | "
            f"Net CAGR: {net_cagr:6.2%} | Gross SR: {gross_sr:5.2f} | "
            f"Net SR: {net_sr:5.2f} | Net Max DD: {net_dd:7.2%}"
        )


if __name__ == "__main__":
    main()