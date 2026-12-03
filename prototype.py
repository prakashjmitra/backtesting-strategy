from collections import deque
from dataclasses import dataclass
import pandas as pd

@dataclass
class Bar:
    date: str
    open: float
    close: float

def run_backtest(csv_path: str = "data/SPY.csv", initial_cash: float = 100_000.0, shares_to_buy: int = 100, slippage_bps: float = 2.0, commission_per_share: float = 0.005, min_commission: float = 1.0) -> float:
    df = pd.read_csv(csv_path).sort_values("date").reset_index(drop=True)
    bars = [Bar(r.date, float(r.open), float(r.close)) for r in df.itertuples(index=False)]
    events, pending_order, shares = deque(), False, 0
    cash = initial_cash
    gross_cash = initial_cash
    history = []

    for i, bar in enumerate(bars):
        events.append(("MARKET", i, bar))
        while events:
            kind, idx, payload = events.popleft()
            if kind == "MARKET":
                if pending_order:
                    events.append(("FILL", idx, payload.open))
                    pending_order = False
                if idx == 0 and shares == 0:
                    events.append(("SIGNAL", idx, "BUY"))
            elif kind == "SIGNAL" and payload == "BUY":
                events.append(("ORDER", idx, shares_to_buy))
            elif kind == "ORDER":
                pending_order = True
            elif kind == "FILL":
                raw_price = payload 
                slip_mult = 1.0 + (slippage_bps / 10_000.0)
                fill_price = raw_price * slip_mult
                fee = max(min_commission, shares_to_buy * commission_per_share)
                cost = payload * shares_to_buy
                notional = fill_price * shares_to_buy
                if cash >= notional + fee:
                    cash -= notional + fee
                    gross_cash -= raw_price * shares_to_buy
                    shares += shares_to_buy
        net_equity = cash + shares * bar.close
        gross_equity = gross_cash + shares * bar.close
        history.append({"date":bar.close, "gross_equity": gross_equity, "net_equity": net_equity})
        
    out = pd.DataFrame(history)
    print(f"Final Gross Equity: ${out['gross_equity'].iloc[-1]:,.2f}")
    print(f"Final Net Equity: ${out["net_equity"].iloc[-1]:,.2f}")
    return out

if __name__ == "__main__":
    run_backtest()