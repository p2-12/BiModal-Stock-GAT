from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="BiModal-Stock-GAT Monitor", layout="wide")
st.title("BiModal-Stock-GAT Dashboard")


def _request(method: str, path: str, **kwargs):
    try:
        resp = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
        payload = resp.json()
        if resp.status_code >= 400:
            st.error(payload.get("detail", payload))
            return {}
        return payload
    except Exception as exc:
        st.error(f"API request failed: {exc}")
        return {}


def _post(path: str, payload: dict):
    return _request("POST", path, json=payload)


def _get(path: str, params=None):
    return _request("GET", path, params=params)


meta = _get("/graph/metadata")
latest_date = meta.get("latest_date") or "2025-12-04"
available_tickers = meta.get("tickers", [])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Portfolio Signals", "Network View", "Training & Evaluation", "Sources & Monitor"]
)

with tab1:
    st.subheader("30-day portfolio signal")
    as_of_date = st.text_input("As-of date", latest_date)
    positions = st.text_area("Current positions", "AAPL, MSFT")
    candidates = st.text_input("Candidate tickers", "NVDA, AMZN")
    if st.button("Run Portfolio Prediction"):
        pos_payload = [
            {"ticker": t.strip().upper(), "shares": 0.0} for t in positions.split(",") if t.strip()
        ]
        cand_payload = [t.strip().upper() for t in candidates.split(",") if t.strip()]
        resp = _post(
            "/predict/portfolio",
            {
                "as_of_date": as_of_date,
                "portfolio_positions": pos_payload,
                "candidate_tickers": cand_payload,
            },
        )
        rows = resp.get("results", [])
        if rows:
            df = pd.DataFrame(rows)
            st.caption(f"Model status: {resp.get('model_status', 'unknown')}")
            st.dataframe(
                df[
                    [
                        "ticker",
                        "signal",
                        "pred_return_30d",
                        "confidence",
                        "uncertainty_interval",
                        "model_status",
                    ]
                ],
                use_container_width=True,
            )
            probs = pd.DataFrame(
                [{"ticker": r["ticker"], **r["class_probs"]} for r in rows]
            ).set_index("ticker")
            st.bar_chart(probs)
            with st.expander("Graph neighbors"):
                st.json({r["ticker"]: r["graph_neighbors"] for r in rows})
        else:
            st.warning("No predictions returned.")

with tab2:
    st.subheader("Per-date stock graph")
    date = st.text_input("Date (YYYY-MM-DD)", latest_date)
    tickers_default = ", ".join(available_tickers[:4])
    tickers = st.text_input("Ticker filter (comma-separated)", tickers_default)
    if st.button("Load Graph"):
        resp = _post(
            "/graph/snapshot",
            {"date": date, "tickers": [t.strip() for t in tickers.split(",") if t.strip()] or None},
        )
        nodes = pd.DataFrame(resp.get("nodes", []))
        edges = pd.DataFrame(resp.get("edges", []))
        if nodes.empty:
            st.warning("No nodes returned.")
        else:
            fig = go.Figure()
            node_pos = {r.id: (i, r.pred_return_30d) for i, r in enumerate(nodes.itertuples())}
            for e in edges.itertuples():
                x0, y0 = node_pos[e.source]
                x1, y1 = node_pos[e.target]
                fig.add_trace(
                    go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line={
                            "width": abs(e.corr_abs) * 5 + 1,
                            "color": "green" if e.corr_sign > 0 else "red",
                        },
                        hoverinfo="none",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=[node_pos[i][0] for i in nodes.id],
                    y=[node_pos[i][1] for i in nodes.id],
                    mode="markers+text",
                    text=nodes["ticker"],
                    marker={
                        "size": 14,
                        "color": nodes["confidence"],
                        "colorscale": "Viridis",
                        "showscale": True,
                    },
                )
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Graph mode: historical labels, not model inference.")
            st.dataframe(nodes)

with tab3:
    st.subheader("Training & Evaluation")
    exp_name = st.text_input("MLflow experiment", "Default")
    runs = _get("/metrics/runs", params={"experiment_name": exp_name}).get("runs", [])
    df = pd.DataFrame(runs)
    st.dataframe(df)
    if not df.empty:
        metric_cols = [c for c in df.columns if c.startswith("metrics.")]
        if metric_cols:
            st.line_chart(df[metric_cols].head(10))
    st.caption(
        "Run training with `python -m src.pipeline.train --dataset artifacts/graph_dataset.pt "
        "--output-dir artifacts/model_bundles/stooq_30d_v1_20260528`, then inspect the candidate "
        "with `python -m src.pipeline.promote inspect --candidate-dir <bundle-dir>`."
    )

with tab4:
    st.subheader("Sources & Monitor")
    health = _get("/sources/health")
    st.json(health)
    mon = _get("/monitor/live")
    st.caption(
        "Persisted, network-free artifact monitor. Bootstrap thresholds are explicitly "
        "uncalibrated; eligibility requests owner review and never launches training."
    )
    st.json(mon.get("latest_ingestion_timestamps", {}))
    decision = mon.get("decision") or {}
    st.metric("Retraining state", decision.get("new_state", mon.get("status", "unavailable")))
    st.write(decision.get("reason", "Run the monitoring CLI to create the first report."))
    metrics = pd.DataFrame(mon.get("metrics", []))
    if not metrics.empty:
        st.dataframe(
            metrics[
                [
                    "layer",
                    "name",
                    "value",
                    "warning_threshold",
                    "failure_threshold",
                    "status",
                ]
            ]
        )
    alerts = mon.get("alerts", [])
    if alerts:
        st.warning(f"{len(alerts)} active monitoring alert(s)")
        st.json(alerts)
    else:
        st.success("No active alerts in the persisted monitoring report")
