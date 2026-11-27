"""Score text sentiment in [-1, +1].

Uses a multilingual transformer (Chinese/Cantonese, Korean, English) when
`transformers` is installed; otherwise falls back to a tiny keyword lexicon so
the pipeline still runs end-to-end (e.g. in --demo mode).
"""

import pandas as pd

from config import SENTIMENT_MODEL

_LEXICON_POS = ["升", "漲", "買", "好", "爆升", "利好", "상승", "매수", "호재", "급등", "좋", "bull", "buy", "up", "beat", "strong"]
_LEXICON_NEG = ["跌", "賣", "差", "爆跌", "利淡", "하락", "매도", "악재", "급락", "나쁘", "bear", "sell", "down", "miss", "weak"]

_pipe = None


def _load_model():
    global _pipe
    if _pipe is None:
        try:
            from transformers import pipeline
            _pipe = pipeline("sentiment-analysis", model=SENTIMENT_MODEL, truncation=True, max_length=256)
        except Exception as e:  # transformers/torch missing or model download failed
            print(f"  (sentiment) transformer unavailable ({type(e).__name__}); using keyword lexicon")
            _pipe = False
    return _pipe


def _lexicon_score(text: str) -> float:
    t = str(text).lower()
    pos = sum(w in t for w in _LEXICON_POS)
    neg = sum(w in t for w in _LEXICON_NEG)
    return 0.0 if pos == neg else (pos - neg) / (pos + neg)


def score_texts(texts: pd.Series, use_model: bool = True) -> pd.Series:
    pipe = _load_model() if use_model else False
    if not pipe:
        return texts.map(_lexicon_score).astype(float)
    sign = {"positive": 1, "neutral": 0, "negative": -1, "label_2": 1, "label_1": 0, "label_0": -1}
    out = pipe(texts.astype(str).tolist(), batch_size=32)
    return pd.Series([sign.get(o["label"].lower(), 0) * o["score"] for o in out], index=texts.index)
