from pathlib import Path
import yfinance as yf

out_path = Path("data/SPY.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)

#SPY is the file trakcing S&P 500
df = yf.download("SPY", start="2020-01-01", auto_adjust=False, progress=False)


if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
    df.columns = df.columns.get_level_values(0)

#column definitions: high - highest price sold during the session, low - lowest price sold during the session, 
# open - price at opening of session, close - price at closing of session
# adj_close - price adjusted for corporate actions, volume- number of shares traded
df = df.reset_index()
df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
df.to_csv(out_path, index=False)

print(f"Saved {len(df)} rows to {out_path}")