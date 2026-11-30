"""Central configuration: exchanges, tickers, social sources and pipeline settings."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

LOOKBACK_DAYS = 10  # social + news window required by the assessment


@dataclass
class Asset:
    ticker: str          # Yahoo Finance symbol (used for prices)
    name: str            # English company name (used for news search)
    keywords: list[str]  # local-language names / codes / cashtags for social search


@dataclass
class SocialSource:
    name: str
    actor_id: str        # Apify actor ID, e.g. "username/actor-name" (pick from https://apify.com/store)
    # Build the actor's run_input for one asset. Every actor has its own input
    # schema, so check the actor's "Input" tab on Apify and adjust this function.
    build_input: callable = None


@dataclass
class Exchange:
    code: str
    name: str
    timezone: str
    close_utc: str       # market close time in UTC, "HH:MM"
    assets: list[Asset]
    sources: list[SocialSource] = field(default_factory=list)


def _since(fmt: str) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).strftime(fmt)


def _names(asset: Asset) -> list[str]:
    """Word keywords only: bare codes like "0700" are too noisy for open search."""
    return [k for k in asset.keywords if not k.isdigit()]


# Budget per run (Apify free plan = $5/month): roughly $0.6 LIHKG + $1.0 Telegram + $1.5 Naver.

# https://apify.com/claude_code_reviewer/lihkg-scraper-en  (keyword search over thread titles)
def _lihkg_input(asset: Asset) -> dict:
    return {"mode": "search", "keywords": _names(asset), "order": "desc_create_time",
            "dateFrom": f"{LOOKBACK_DAYS}d", "maxItems": 30}


# https://apify.com/lofomachines/telegram-keyword-search-scraper  (public channel posts)
def _telegram_input(country: str, lang: str):
    def build(asset: Asset) -> dict:
        return {"mode": "keyword", "keywords": _names(asset), "afterDate": _since("%Y-%m-%d"),
                "maxResultsPerKeyword": 25, "countryCode": country, "languageCode": lang}
    return build


# https://apify.com/hgservices/naver-stock-discussion-scraper  (종목토론실 boards)
def _naver_input(asset: Asset) -> dict:
    return {"stocks": [asset.ticker.split(".")[0]], "dateFrom": _since("%Y-%m-%d"), "maxResults": 120}


EXCHANGES: list[Exchange] = [
    Exchange(
        code="HKEX",
        name="Hong Kong (Hang Seng)",
        timezone="Asia/Hong_Kong",
        close_utc="08:00",  # 16:00 HKT
        assets=[
            Asset("0700.HK", "Tencent", ["騰訊", "0700", "Tencent"]),
            Asset("9988.HK", "Alibaba", ["阿里巴巴", "9988", "阿里"]),
            Asset("3690.HK", "Meituan", ["美團", "3690"]),
            Asset("1810.HK", "Xiaomi", ["小米", "1810"]),
            Asset("0005.HK", "HSBC", ["滙豐", "匯豐", "0005", "HSBC"]),
        ],
        sources=[
            SocialSource("LIHKG", actor_id="claude_code_reviewer/lihkg-scraper-en", build_input=_lihkg_input),
            SocialSource("Telegram", actor_id="lofomachines/telegram-keyword-search-scraper",
                         build_input=_telegram_input("hk", "zh")),
        ],
    ),
    Exchange(
        code="KRX",
        name="South Korea (KRX)",
        timezone="Asia/Seoul",
        close_utc="06:30",  # 15:30 KST
        assets=[
            Asset("005930.KS", "Samsung Electronics", ["삼성전자", "005930"]),
            Asset("000660.KS", "SK Hynix", ["SK하이닉스", "하이닉스", "000660"]),
            Asset("035420.KS", "NAVER", ["네이버", "NAVER", "035420"]),
            Asset("035720.KS", "Kakao", ["카카오", "035720"]),
            Asset("005380.KS", "Hyundai Motor", ["현대차", "현대자동차", "005380"]),
        ],
        sources=[
            SocialSource("Naver Finance", actor_id="hgservices/naver-stock-discussion-scraper",
                         build_input=_naver_input),
            SocialSource("Telegram", actor_id="lofomachines/telegram-keyword-search-scraper",
                         build_input=_telegram_input("kr", "ko")),
        ],
    ),
]

# Sentiment model: multilingual (handles Chinese/Cantonese + Korean + English)
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
