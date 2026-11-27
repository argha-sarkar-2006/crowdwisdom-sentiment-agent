"""Synthetic data so the full pipeline runs without API keys (`python main.py --demo`).

Posts are generated with a weak link to the NEXT day's return, so the model
has a real (but noisy) signal to find. Never present demo output as results.
"""

import numpy as np
import pandas as pd

from config import LOOKBACK_DAYS, Exchange

_POS = {"HKEX": ["好消息 爆升", "利好 買入", "業績好 升"], "KRX": ["호재 매수", "급등 상승", "실적 좋아 상승"]}
_NEG = {"HKEX": ["利淡 跌", "賣出 爆跌", "業績差 跌"], "KRX": ["악재 매도", "급락 하락", "실적 나쁘 하락"]}
_NEU = {"HKEX": ["睇定啲先", "今日成交一般"], "KRX": ["관망 중", "거래량 보통"]}


def demo_data(ex: Exchange, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed + len(ex.code))
    end = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    days = pd.bdate_range(end=end, periods=60)
    hh, mm = map(int, ex.close_utc.split(":"))
    window_start = end - pd.Timedelta(days=LOOKBACK_DAYS)

    prices, posts, news = [], [], []
    for a_i, asset in enumerate(ex.assets):
        rets = rng.normal(0, 0.018, len(days))
        close = 100 * (1 + a_i) * np.cumprod(1 + rets)
        for i, d in enumerate(days):
            o = close[i - 1] if i else close[i]
            prices.append(dict(date=d, exchange=ex.code, ticker=asset.ticker, open=o,
                               high=max(o, close[i]) * (1 + abs(rng.normal(0, .006))),
                               low=min(o, close[i]) * (1 - abs(rng.normal(0, .006))),
                               close=close[i], volume=int(rng.integers(1e6, 5e6))))
            if d < window_start:
                continue
            # tomorrow's move -> today's chatter leans that way (unknown future for the last day)
            nxt = rets[i + 1] if i + 1 < len(days) else rng.normal(0, 0.018)
            for src in ex.sources:
                for _ in range(rng.poisson(12 + 400 * abs(nxt))):
                    p = rng.random()
                    bank = _POS if p < 0.5 + 12 * nxt else _NEG if p < 0.85 else _NEU
                    minute = int(rng.integers(0, hh * 60 + mm))  # before close -> counts for day d
                    posts.append(dict(
                        ts_utc=pd.Timestamp(d, tz="UTC") + pd.Timedelta(minutes=minute),
                        exchange=ex.code, ticker=asset.ticker, source=src.name,
                        text=f"{asset.keywords[0]} {rng.choice(bank[ex.code])}",
                        likes=int(rng.pareto(1.5) * 5), reposts=int(rng.pareto(2) * 2),
                        views=int(rng.pareto(1.2) * 100), followers=int(rng.pareto(1.1) * 200), url=""))
            if rng.random() < 0.5:
                word = "beat strong buy" if nxt > 0 else "miss weak sell"
                news.append(dict(ts_utc=pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=1), exchange=ex.code,
                                 ticker=asset.ticker, title=f"{asset.name} {word}", text=f"{asset.name} {word}", url=""))
    return pd.DataFrame(prices), pd.DataFrame(posts), pd.DataFrame(news)
