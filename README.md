# Bollinger-Bands
Finding Edge using Bollinger Bands

Do its own analysis then - reconcile to what has been done before


## Screener

```bash
pip install -r knowledge/requirements.txt
python scripts/screener.py                 # tickers from knowledge/tickers.txt
python scripts/screener.py SPY QQQ NVDA    # ad-hoc tickers
python scripts/screener.py --recent 5      # also show rejects from the last 5 bars
python scripts/screener.py --horizon 10    # score on a 10-day horizon (1/3/5/10)
python scripts/screener.py --demo          # offline synthetic data, pipeline test only
```

**Setup** (last completed daily bar, BB 20/2):
- Upper reject: `High > upper` and `Close <= upper` -> call credit spread
- Lower reject: `Low < lower` and `Close >= lower` -> put credit spread

**Scoring** - each hit is compared with the ticker's own 5y history of (a) the same reject pattern,
(b) the same pattern in the same 200d-SMA trend regime, (c) closes *outside* the band (continuation case),
against an all-days baseline. Per horizon (1/3/5/10d) it reports price-reverted rate, "strike held"
(signal-day high/low not breached - proxy for a short strike at the extreme), and touch of the 20d mean.
Score 50 = no edge vs. baseline; small samples are shrunk toward the baseline; events are
de-clustered and only use outcomes that were already known at the time (no look-ahead).

Not modelled: option prices/IV, earnings dates, spread width, commissions. Stats are historical, not a forecast.
