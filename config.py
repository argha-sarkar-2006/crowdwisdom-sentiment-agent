"""Central configuration: exchanges, tickers, social sources and pipeline settings."""

from dataclasses import dataclass, field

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


def _default_input(asset: Asset) -> dict:
    """Generic run_input. Replace per actor once you've chosen one on the Apify Store."""
    return {"searchTerms": asset.keywords, "maxItems": 200}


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
            # TODO: choose 2 sources from the brief (LIHKG, Futu/Moomoo, AAStocks/ETNet, Telegram)
            SocialSource("LIHKG", actor_id="REPLACE_WITH_APIFY_ACTOR_ID", build_input=_default_input),
            SocialSource("Telegram", actor_id="REPLACE_WITH_APIFY_ACTOR_ID", build_input=_default_input),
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
            # TODO: choose 2 sources from the brief (Naver Finance, Daum, KakaoTalk/Telegram, Blind)
            SocialSource("Naver Finance", actor_id="REPLACE_WITH_APIFY_ACTOR_ID", build_input=_default_input),
            SocialSource("Telegram", actor_id="REPLACE_WITH_APIFY_ACTOR_ID", build_input=_default_input),
        ],
    ),
]

# Sentiment model: multilingual (handles Chinese/Cantonese + Korean + English)
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
