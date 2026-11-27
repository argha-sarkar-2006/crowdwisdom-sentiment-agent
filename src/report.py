"""Visual HTML report: tickers ranked by mentions / sentiment, per exchange."""

import html
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_CSS = """
:root{color-scheme:light} html{background:#fff}
body{font-family:system-ui,-apple-system,sans-serif;margin:32px auto;max-width:1150px;color:#1d1d1f;background:#fff;padding:0 16px}
h1{margin-bottom:4px} .sub{color:#666;margin-top:0} h2{margin-top:44px;border-bottom:2px solid #eee;padding-bottom:6px}
table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}
th,td{padding:7px 10px;border-bottom:1px solid #eee;text-align:right} th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{background:#fafafa} .UP{color:#0a7d32;font-weight:600} .DOWN{color:#c62828;font-weight:600}
.LONG{background:#e7f6ec} .SHORT{background:#fdecea} .metrics{display:flex;gap:16px;flex-wrap:wrap}
.m{background:#f6f7f9;border-radius:10px;padding:10px 16px} .m b{display:block;font-size:20px}
.demo{background:#fff4d6;border:1px solid #f0c36d;padding:10px 14px;border-radius:8px}
"""


def _table(summary: pd.DataFrame) -> str:
    cols = [("ticker", "Ticker"), ("name", "Asset"), ("close", "Price"), ("mentions_10d", "Mentions (10d)"),
            ("sentiment_10d", "Sentiment"), ("direction", "Direction"), ("position", "Position"),
            ("pred_close", "Pred. n+1"), ("support_1", "S1"), ("resistance_1", "R1"),
            ("swing_support", "Swing low"), ("swing_resistance", "Swing high")]
    head = "".join(f"<th>{t}</th>" for _, t in cols)
    rows = []
    for _, r in summary.iterrows():
        cells = []
        for c, _ in cols:
            v = r[c]
            txt = f"{v:,.2f}" if isinstance(v, float) else html.escape(str(v))
            cls = f' class="{v}"' if c in ("direction",) else ""
            cells.append(f"<td{cls}>{txt}</td>")
        rows.append(f'<tr class="{r["position"]}">' + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def _figure(summary: pd.DataFrame, feats: pd.DataFrame, oos: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                        subplot_titles=("Mentions (bar colour = sentiment)", "Out-of-sample: predicted vs actual next close"))
    s = summary.sort_values("mentions_10d")
    fig.add_bar(y=s["ticker"], x=s["mentions_10d"], orientation="h",
                marker=dict(color=s["sentiment_10d"], colorscale="RdYlGn", cmin=-1, cmax=1, showscale=False),
                text=s["sentiment_10d"].round(2), textposition="outside", row=1, col=1, showlegend=False)
    fig.update_xaxes(range=[0, max(s["mentions_10d"].max(), 1) * 1.2], row=1, col=1)
    if not oos.empty:
        fig.add_scatter(x=oos["next_close"], y=oos["pred_close"], mode="markers", text=oos["ticker"],
                        name="model", marker=dict(size=8), row=1, col=2)
        lo, hi = oos["next_close"].min(), oos["next_close"].max()
        fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dot", color="#999"),
                        name="perfect", row=1, col=2)
        fig.update_xaxes(title_text="actual", type="log", row=1, col=2)
        fig.update_yaxes(title_text="predicted", type="log", row=1, col=2)
    fig.update_layout(height=430, margin=dict(t=50, l=10, r=10, b=10), legend=dict(orientation="h", y=-0.15))
    return fig


def write_report(sections: list[dict], path: str, demo: bool) -> str:
    parts = [f"<html><head><meta charset='utf-8'><title>Sentiment Price Prediction Report</title>"
             f"<style>{_CSS}</style></head><body>",
             "<h1>Social Sentiment → n+1 Price Prediction</h1>",
             f"<p class='sub'>Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · "
             "sources: Apify social scrapers + Exa news · model: Ridge on next-day return, walk-forward validated</p>"]
    if demo:
        parts.append("<p class='demo'><b>DEMO DATA.</b> Synthetic posts and prices, for checking the pipeline only.</p>")
    first = True
    for sec in sections:
        m = sec["metrics"]
        parts.append(f"<h2>{html.escape(sec['exchange_name'])}</h2>")
        if "model_mae" in m:
            parts.append("<div class='metrics'>" + "".join(
                f"<div class='m'>{k}<b>{v}</b></div>" for k, v in [
                    ("Model MAE", f"{m['model_mae']:.3f}"), ("Naive MAE", f"{m['naive_mae']:.3f}"),
                    ("Direction accuracy", f"{m['direction_acc']:.0%}"),
                    ("Test days / rows", f"{m['test_days']} / {m['test_rows']}"),
                    ("Beats naive?", "yes" if m["beats_naive"] else "no")]) + "</div>")
        else:
            parts.append(f"<p>{html.escape(str(m))}</p>")
        parts.append(_table(sec["summary"]))
        fig = _figure(sec["summary"], sec["features"], sec["oos"])
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False))
        first = False
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path
