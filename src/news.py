"""Recent news per asset from Exa (exa.com)."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from config import LOOKBACK_DAYS, Exchange

NEWS_COLUMNS = ["ts_utc", "exchange", "ticker", "title", "text", "url"]


def fetch_exchange_news(ex: Exchange, exa_api_key: str, per_asset: int = 10) -> pd.DataFrame:
    from exa_py import Exa

    exa = Exa(exa_api_key)
    since = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for asset in ex.assets:
        res = exa.search_and_contents(
            f"{asset.name} stock news",
            num_results=per_asset,
            start_published_date=since,
            text={"max_characters": 1500},
        )
        for r in res.results:
            rows.append({
                "ts_utc": r.published_date,
                "exchange": ex.code,
                "ticker": asset.ticker,
                "title": r.title or "",
                "text": (r.title or "") + ". " + (r.text or ""),
                "url": r.url,
            })
        print(f"  {ex.code} Exa news      {asset.ticker:<10} {len(res.results):>4} articles")
    df = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    return df.dropna(subset=["ts_utc"])
