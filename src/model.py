"""Next-bar (n+1) price prediction with walk-forward, out-of-sample validation.

The model predicts the next-day RETURN (scale-free, so one model can be pooled
across all tickers of an exchange), then converts it back to a price.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

FEATURES = ["social_sent", "mentions_z", "news_sent", "ret_1d"]


def _fit(train: pd.DataFrame) -> Ridge:
    return Ridge(alpha=1.0).fit(train[FEATURES], train["target_ret"])


def walk_forward(df: pd.DataFrame, min_train_days: int = 4) -> tuple[pd.DataFrame, dict]:
    """For each test day d: train only on days < d, predict day d's next close.
    Returns per-row out-of-sample predictions and summary metrics vs a naive
    'tomorrow = today' baseline."""
    data = df.dropna(subset=FEATURES + ["target_ret"]).sort_values("date")
    days = sorted(data["date"].unique())
    preds = []
    for i in range(min_train_days, len(days)):
        train = data[data["date"] < days[i]]
        test = data[data["date"] == days[i]].copy()
        test["pred_ret"] = _fit(train).predict(test[FEATURES])
        preds.append(test)
    if not preds:
        return pd.DataFrame(), {"note": f"need > {min_train_days} days with features"}
    oos = pd.concat(preds)
    oos["pred_close"] = oos["close"] * (1 + oos["pred_ret"])
    metrics = {
        "test_rows": len(oos),
        "test_days": oos["date"].nunique(),
        "model_mae": float(np.mean(np.abs(oos["pred_close"] - oos["next_close"]))),
        "naive_mae": float(np.mean(np.abs(oos["close"] - oos["next_close"]))),
        "direction_acc": float(np.mean(np.sign(oos["pred_ret"]) == np.sign(oos["target_ret"]))),
    }
    metrics["beats_naive"] = metrics["model_mae"] < metrics["naive_mae"]
    return oos, metrics


def predict_next(df: pd.DataFrame, threshold: float = 0.005) -> pd.DataFrame:
    """Train on all labelled rows, predict n+1 for each ticker's latest bar."""
    train = df.dropna(subset=FEATURES + ["target_ret"])
    latest = df.sort_values("date").groupby("ticker").tail(1).copy()
    latest[FEATURES] = latest[FEATURES].fillna(0)
    latest["pred_ret"] = _fit(train).predict(latest[FEATURES])
    latest["pred_close"] = latest["close"] * (1 + latest["pred_ret"])
    latest["direction"] = np.where(latest["pred_ret"] >= 0, "UP", "DOWN")
    latest["position"] = np.select(
        [latest["pred_ret"] > threshold, latest["pred_ret"] < -threshold], ["LONG", "SHORT"], "FLAT")
    return latest
