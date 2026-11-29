from collections import deque
from dataclasses import dataclass
import pandas as pd

@dataclass
class Bar:
    date: str
    open: float
    close: float

def run_backtest(csv_path: str = "data/SPY.csv", cash: float = 100_000.0, shares_to_buy: int = 100) -> float:
    df = pd.read_csv(csv_path).sort_values("date").reset_index(drop=True)
    bars = [Bar(r.date, float(r.open), float(r.close)) for r in df.itertuples(index=False)]
    events, pending_order, shares, equity = deque(), False, 0, cash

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
                cost = payload * shares_to_buy
                if cash >= cost:
                    cash -= cost
                    shares += shares_to_buy
        equity = cash + shares * bar.close

    print(f"Final equity: ${equity:,.2f} | Cash: ${cash:,.2f} | Shares: {shares}")
    return equity

if __name__ == "__main__":
    run_backtest()