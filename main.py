"""Run the full pipeline.

    python main.py --demo          # synthetic data, no API keys needed
    python main.py                 # live: Apify + Exa + Yahoo Finance (needs .env)
    python main.py --no-model      # live, but keyword sentiment instead of the transformer
"""

import argparse
import os

import pandas as pd

from config import EXCHANGES, LOOKBACK_DAYS
from src import features, levels, model, report, sentiment


def collect(ex, demo: bool):
    if demo:
        from src.demo import demo_data
        return demo_data(ex)
    from src import news, prices, social
    print(f"[{ex.code}] fetching prices, social posts and news")
    p = prices.fetch_exchange_prices(ex)
    s = social.scrape_exchange(ex, os.environ["APIFY_TOKEN"])
    n = news.fetch_exchange_news(ex, os.environ["EXA_API_KEY"])
    return p, s, n


def run(demo: bool, use_model: bool, out: str):
    sections = []
    for ex in EXCHANGES:
        px, posts, news = collect(ex, demo)
        print(f"[{ex.code}] {len(px)} price bars · {len(posts)} posts · {len(news)} news articles")
        posts.to_csv(f"data/{ex.code}_posts.csv", index=False)
        news.to_csv(f"data/{ex.code}_news.csv", index=False)

        posts["sentiment"] = sentiment.score_texts(posts["text"], use_model=use_model and not demo)
        news["sentiment"] = sentiment.score_texts(news["text"], use_model=use_model and not demo)

        feats = features.build_features(ex, posts, news, px)
        # Model only on the social window: older bars have no sentiment to learn from.
        window_start = feats["date"].max() - pd.Timedelta(days=LOOKBACK_DAYS)
        feats_w = feats[feats["date"] >= window_start]
        feats.to_csv(f"data/{ex.code}_features.csv", index=False)

        oos, metrics = model.walk_forward(feats_w)
        nxt = model.predict_next(feats_w)
        print(f"[{ex.code}] walk-forward: {metrics}")

        agg = (feats_w.groupby("ticker")
               .apply(lambda g: pd.Series({
                   "mentions_10d": g["mentions"].sum(),
                   "sentiment_10d": (g["social_sent"] * g["mentions"]).sum() / max(g["mentions"].sum(), 1)}),
                   include_groups=False)
               .reset_index())
        names = pd.DataFrame([{"ticker": a.ticker, "name": a.name} for a in ex.assets])
        summary = (names.merge(nxt[["ticker", "close", "pred_close", "direction", "position"]], on="ticker")
                   .merge(agg, on="ticker").merge(levels.support_resistance(px), on="ticker")
                   .sort_values(["mentions_10d", "sentiment_10d"], ascending=False))
        summary.to_csv(f"data/{ex.code}_summary.csv", index=False)
        sections.append(dict(exchange_name=ex.name, summary=summary, features=feats_w, oos=oos, metrics=metrics))

    path = report.write_report(sections, out, demo)
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data (no API keys)")
    ap.add_argument("--no-model", action="store_true", help="keyword sentiment instead of transformer")
    ap.add_argument("--out", default="reports/report.html")
    args = ap.parse_args()
    if not args.demo:
        from dotenv import load_dotenv
        load_dotenv()
        missing = [k for k in ("APIFY_TOKEN", "EXA_API_KEY") if not os.environ.get(k)]
        if missing:
            raise SystemExit(f"Missing {', '.join(missing)} in .env (or run with --demo)")
    run(demo=args.demo, use_model=not args.no_model, out=args.out)
