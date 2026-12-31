# Event-Driven Backtester

A compact Python event-driven backtesting and alpha-evaluation prototype focused on **point-in-time (PIT) data gating**, **next-bar execution**, **transaction-cost decay**, **buy-and-hold benchmarking**, and **automated no-lookahead verification**.

## Architecture & Point-in-Time Design

- **Event loop (`prototype.py`):** Processes `MARKET`, `SIGNAL`, `ORDER`, and `FILL` events deterministically through a FIFO queue (`collections.deque`), marking portfolios to market on bar `close` after queued events for that bar settle.
- **Strict PIT gating:** Signal functions (`ma_crossover_signal` and `zscore_mean_reversion_signal`) only inspect `bars[: idx + 1]`, preventing future-bar leakage into crossovers or rolling z-scores.
- **Next-bar execution:** Orders emitted on bar `t` queue as pending and fill on bar `t + 1`'s `open` price, with separate `gross_cash`/`gross_shares` and `cash`/`shares` ledgers so gross vs. net equity remain comparable.
- **Benchmark alignment:** `compute_benchmark_equity` mirrors the same initial cash, share sizing, next-bar fill rule, and cost parameters on `SPY` buy-and-hold.

## Execution & Cost Model

- **Slippage:** Configurable basis-point penalty (`slippage_bps`), applied adversely (`open * (1 + bps)` on buys, `open * (1 - bps)` on sells).
- **Commissions:** `max(min_commission, shares * commission_per_share)` (defaults: `0.005` per share, `$1.00` minimum).
- **Turnover tracking:** Records per-bar `traded_notional` and computes turnover as total traded notional divided by average `net_equity`.

## How to Run

From the repository root with your virtual environment active:

```bash
# 1. Fetch/refresh local daily SPY bars (if not already present)
python fetch_data.py

# 2. Run baseline 20/50 MA crossover + slippage sensitivity sweep
python run_backtest.py

# 3. Compare 20/50 MA crossover vs. z-score mean reversion across slippage levels
python compare_strategies.py

# 4. Run automated no-lookahead tests
PYTHONPATH=. pytest -v
```

## Empirical Results: SPY 20/50 MA Crossover

Using the local `SPY.csv` dataset (`$100,000` initial cash, `100` shares per order, `0.005`/share commission with `$1.00` minimum, `28` fills):

### Baseline vs. Benchmark (2.0 bps Slippage)

| Series | Final Equity | CAGR | Sharpe | Max Drawdown | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Gross (20/50 MA)** | `$122,716.01` | `3.02%` | `0.59` | `-12.62%` | `-17.99%` rel. return, `-0.11` excess Sharpe vs. bench |
| **Net (20/50 MA)** | `$122,419.57` | `2.98%` | `0.58` | `-12.72%` | `-18.29%` rel. return, `-0.11` excess Sharpe vs. bench |
| **Benchmark (Buy & Hold)** | `$140,708.58` | `5.09%` | `0.69` | `-11.34%` | `40.71%` total return under matching fill/cost rules |

### Slippage Sensitivity Sweep

| Slippage | Final Net Equity | Net CAGR | Gross Sharpe | Net Sharpe | Net Max Drawdown |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0 bps` | `$122,688.01` | `3.01%` | `0.59` | `0.59` | `-12.63%` |
| `2.0 bps` | `$122,419.57` | `2.98%` | `0.59` | `0.58` | `-12.72%` |
| `10.0 bps` | `$121,345.84` | `2.85%` | `0.59` | `0.56` | `-13.07%` |
| `25.0 bps` | `$119,332.59` | `2.60%` | `0.59` | `0.51` | `-13.73%` |

## Limitations & Key Takeaways

- **Single-asset, long-only scope:** Evaluated on `SPY` daily bars with fixed share sizing rather than multi-asset portfolio optimization, shorting, or volume/liquidity participation caps.
- **Honest alpha diagnostics:** Even before slippage, the 20/50 MA crossover lagged buy-and-hold (`$122,688.01` vs. `$140,708.58`), and raising slippage to `25.0 bps` cut final net equity by `$3,355.42` and Net Sharpe from `0.59` to `0.51`.
- **Verification:** `tests/test_no_lookahead.py` passes `4/4` parametrized checks (`0.52s`), confirming identical pre-cutoff equity and signals after perturbing `open`/`close` prices past index `200` for both `ma_crossover` and `mean_reversion`.
