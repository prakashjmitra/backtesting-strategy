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
