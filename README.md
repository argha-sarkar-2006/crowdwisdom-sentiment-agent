# Hang Seng & KRX Social-Sentiment Price Prediction Agent

Python pipeline that scrapes retail-investor chatter (Apify) and recent news (Exa),
scores multilingual sentiment, and predicts each asset's **next-bar (n+1) close**,
validated **walk-forward, out-of-sample**. Produces a visual HTML report ranking
tickers by mentions, sentiment and direction for each exchange.

## Coverage

| Exchange | Assets (5 each) | Social sources (2 each) |
|---|---|---|
| Hong Kong (HKEX) | Tencent, Alibaba, Meituan, Xiaomi, HSBC | _fill in: e.g. LIHKG + Telegram_ |
| South Korea (KRX) | Samsung, SK Hynix, NAVER, Kakao, Hyundai | _fill in: e.g. Naver Finance + Telegram_ |

News for every asset comes from Exa (last 10 days).

## Pipeline

```
Apify actors ─► social posts ─┐
Exa search   ─► news ─────────┼─► sentiment (XLM-RoBERTa, -1..+1)
yfinance     ─► daily OHLCV ──┘          │
                                         ▼
          trading-day alignment (post after close → next day, UTC)
                                         ▼
     features per ticker/day: weighted social sentiment, mention spike (z),
                              news sentiment, 1-day return
                                         ▼
       Ridge on next-day return ─► walk-forward test vs naive baseline
                                         ▼
     n+1 price · direction · position · pivots & swing support/resistance
                                         ▼
                          reports/report.html  +  data/*.csv
```

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --demo        # synthetic data, no keys: checks the whole pipeline
cp .env.example .env         # add APIFY_TOKEN and EXA_API_KEY
python main.py               # live run
```

Before a live run, set the Apify actor IDs (and each actor's `run_input`) in `config.py`.

## Apify actors used

| Exchange | Source | Actor ID |
|---|---|---|
| HKEX | | |
| HKEX | | |
| KRX | | |
| KRX | | |

## Design choices

- **No look-ahead:** a post is counted toward the first trading day whose close it
  could still influence (`src/features.py: assign_trading_day`).
- **Predict returns, not prices:** returns are scale-free, so one model is pooled
  across the 5 tickers of an exchange, which matters with only ~7 trading days of data.
- **Honest validation:** each test day is predicted by a model trained only on
  earlier days, and compared with the naive "tomorrow = today" forecast.
- **Mention spikes** are z-scored per ticker, since a jump in chatter matters more
  than raw volume.

## Results

`site/index.html` is the report from a `--demo` run (synthetic data, clearly
labelled) and is what the Vercel deployment serves. Live walk-forward metrics
will be added after a run with real Apify + Exa data.

To refresh the hosted report after a run: `cp reports/report.html site/index.html`.
