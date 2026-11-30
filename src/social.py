"""Social post ingestion through Apify actors, normalised to one schema.

Every post becomes a row with these columns:
    ts_utc, exchange, ticker, source, text, likes, reposts, views, followers, url
"""

from datetime import datetime, timedelta, timezone

import pandas as pd

from config import LOOKBACK_DAYS, Exchange

POST_COLUMNS = ["ts_utc", "exchange", "ticker", "source", "text",
                "likes", "reposts", "views", "followers", "url"]

# Actors name their output fields differently; try these keys in order.
FIELD_ALIASES = {
    # LIHKG: created_at, own_text/title, like_count, reply_count, thread_url
    # Telegram: date, text, reactions {emoji: n}, view_count, channel_info.subscribers, source_url
    # Naver: writtenAt, title + text, likes, views, url
    "ts_utc": ["writtenAt", "created_at", "createdAt", "date", "timestamp", "postedAt", "publishedAt"],
    "text": ["own_text", "text", "content", "body", "title", "fullText"],
    "likes": ["likes", "like_count", "likeCount", "favoriteCount", "upvotes", "reactions"],
    "reposts": ["reposts", "reply_count", "retweetCount", "shares", "forwards", "commentCount"],
    "views": ["views", "view_count", "viewCount", "impressions"],
    "followers": ["followers", "subscribers", "authorFollowers", "followerCount"],
    "url": ["url", "thread_url", "source_url", "link", "postUrl"],
}


def _pick(item: dict, keys: list[str], default=None):
    for k in keys:
        if k in item and item[k] not in (None, ""):
            return item[k]
        # one level of nesting, e.g. {"author": {"followers": 10}}
        for v in item.values():
            if isinstance(v, dict) and k in v and v[k] not in (None, ""):
                return v[k]
    return default


def normalise(items: list[dict], exchange: str, ticker: str, source: str) -> pd.DataFrame:
    rows = []
    for it in items:
        if it.get("type") == "notice":  # Naver's "no posts / unknown stock" rows
            continue
        row = {col: _pick(it, aliases) for col, aliases in FIELD_ALIASES.items()}
        if isinstance(row["likes"], dict):  # Telegram reactions: {"👍": 42, "🔥": 3}
            row["likes"] = sum(v for v in row["likes"].values() if isinstance(v, (int, float)))
        if it.get("title") and row["text"] != it["title"] and it.get("writtenAt"):
            row["text"] = f'{it["title"]}\n{row["text"]}'  # Naver titles carry much of the sentiment
        row.update(exchange=exchange, ticker=ticker, source=source)
        rows.append(row)
    df = pd.DataFrame(rows, columns=POST_COLUMNS)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    for c in ["likes", "reposts", "views", "followers"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df.dropna(subset=["ts_utc", "text"])


def scrape_exchange(ex: Exchange, apify_token: str) -> pd.DataFrame:
    """Run each configured actor for each asset and return normalised posts."""
    from apify_client import ApifyClient

    client = ApifyClient(apify_token)
    since = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    frames = []
    for src in ex.sources:
        if src.actor_id.startswith("REPLACE"):
            raise ValueError(f"Set an Apify actor ID for {ex.code}/{src.name} in config.py")
        for asset in ex.assets:
            run = client.actor(src.actor_id).call(run_input=src.build_input(asset))
            items = list(client.dataset(run["defaultDatasetId"]).iterate_items())
            df = normalise(items, ex.code, asset.ticker, src.name)
            frames.append(df[df["ts_utc"] >= since])
            print(f"  {ex.code} {src.name:<14} {asset.ticker:<10} {len(frames[-1]):>4} posts")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=POST_COLUMNS)
