"""Align posts/news to trading days and build the per-(ticker, day) feature table."""

import numpy as np
import pandas as pd

from config import Exchange


def post_weight(likes: pd.Series, reposts: pd.Series, views: pd.Series, followers: pd.Series) -> pd.Series:
    """How much one post should count in its day's sentiment average.

    All inputs are non-negative numbers (missing values are already 0).
    Return a Series of non-negative weights, same index as the inputs.
    """
    # log1p tames the heavy tail: going from 0 to 10 likes matters more than 1,000 to 1,010.
    # Reposts spread a view to new readers, so they count double a like. Views are
    # passive, so they count a quarter. Followers add reach but not agreement, so
    # they get a smaller boost. Base of 1 keeps zero-engagement posts in the average,
    # since LIHKG and Naver boards often hide follower counts.
    engagement = np.log1p(likes) + 2.0 * np.log1p(reposts) + 0.25 * np.log1p(views)
    reach = 0.5 * np.log1p(followers)
    return 1.0 + engagement + reach


def assign_trading_day(ts_utc: pd.Series, ex: Exchange, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each timestamp to the trading day whose CLOSE it can influence.

    A post after today's close can only move tomorrow's price, so it is shifted
    to the next trading day. This prevents look-ahead leakage.
    """
    hh, mm = map(int, ex.close_utc.split(":"))
    day = ts_utc.dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    after_close = (ts_utc.dt.hour * 60 + ts_utc.dt.minute) > hh * 60 + mm
    day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    # roll weekends/holidays forward to the next trading day
    idx = np.searchsorted(trading_days.values, day.values, side="left")
    valid = idx < len(trading_days)
    out = pd.Series(pd.NaT, index=ts_utc.index, dtype="datetime64[ns]")
    out[valid] = trading_days.values[idx[valid]]
    return out


def build_features(ex: Exchange, posts: pd.DataFrame, news: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    trading_days = pd.DatetimeIndex(sorted(prices["date"].unique()))

    posts = posts.copy()
    posts["date"] = assign_trading_day(posts["ts_utc"], ex, trading_days)
    posts["w"] = post_weight(posts["likes"], posts["reposts"], posts["views"], posts["followers"]).clip(lower=0)
    posts["ws"] = posts["w"] * posts["sentiment"]
    social = (posts.dropna(subset=["date"])
              .groupby(["ticker", "date"])
              .agg(mentions=("text", "size"), w_sum=("w", "sum"), ws_sum=("ws", "sum"),
                   engagement=("likes", "sum"))
              .reset_index())
    social["social_sent"] = np.where(social["w_sum"] > 0, social["ws_sum"] / social["w_sum"], 0.0)

    news = news.copy()
    news["date"] = assign_trading_day(news["ts_utc"], ex, trading_days)
    news_agg = (news.dropna(subset=["date"]).groupby(["ticker", "date"])
                .agg(news_sent=("sentiment", "mean"), news_count=("text", "size")).reset_index())

    df = prices.sort_values(["ticker", "date"]).copy()
    df["ret_1d"] = df.groupby("ticker")["close"].pct_change()
    df["next_close"] = df.groupby("ticker")["close"].shift(-1)
    df["target_ret"] = df["next_close"] / df["close"] - 1

    df = df.merge(social[["ticker", "date", "mentions", "social_sent", "engagement"]], on=["ticker", "date"], how="left")
    df = df.merge(news_agg, on=["ticker", "date"], how="left")
    df[["mentions", "engagement", "news_count"]] = df[["mentions", "engagement", "news_count"]].fillna(0)
    df[["social_sent", "news_sent"]] = df[["social_sent", "news_sent"]].fillna(0.0)
    # mentions relative to the ticker's own average (a spike matters more than the raw count)
    df["mentions_z"] = df.groupby("ticker")["mentions"].transform(lambda s: (s - s.mean()) / (s.std() or 1))
    return df
