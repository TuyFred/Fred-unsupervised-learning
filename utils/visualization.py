"""Plotly charts with a consistent academic navy theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.constants import FINANCIAL_COLORS, ISOKO_COLORS, NAVY, STEEL


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#1A2332", family="Segoe UI, sans-serif"),
        title_font=dict(size=16, color=NAVY),
        margin=dict(l=40, r=20, t=60, b=40),
        legend_title_text="",
    )
    return fig


def bar_counts(series: pd.Series, title: str, color_map: dict | None = None, names: dict | None = None) -> go.Figure:
    counts = series.value_counts().sort_index()
    labels = [names.get(i, str(i)) if names else str(i) for i in counts.index]
    colors = [color_map.get(i, STEEL) for i in counts.index] if color_map else STEEL
    fig = go.Figure(go.Bar(x=labels, y=counts.values, marker_color=colors, text=counts.values, textposition="outside"))
    fig.update_yaxes(title="Count")
    return _style(fig, title)


def pie_counts(series: pd.Series, title: str, names: dict | None = None, color_map: dict | None = None) -> go.Figure:
    counts = series.value_counts().sort_index()
    labels = [names.get(i, str(i)) if names else str(i) for i in counts.index]
    colors = [color_map.get(i, STEEL) for i in counts.index] if color_map else None
    fig = go.Figure(go.Pie(labels=labels, values=counts.values, marker=dict(colors=colors), hole=0.35))
    return _style(fig, title)


def grouped_means(df: pd.DataFrame, cluster_col: str, value_col: str, title: str, names: dict | None = None) -> go.Figure:
    means = df.groupby(cluster_col)[value_col].mean().sort_index()
    labels = [names.get(i, str(i)) if names else str(i) for i in means.index]
    fig = go.Figure(go.Bar(x=labels, y=means.values, marker_color=STEEL, text=[round(v, 2) for v in means.values], textposition="outside"))
    fig.update_yaxes(title=value_col)
    return _style(fig, title)


def pca_scatter(
    df: pd.DataFrame,
    cluster_col: str,
    title: str,
    names: dict | None = None,
    color_map: dict | None = None,
    extra: pd.DataFrame | None = None,
) -> go.Figure:
    plot_df = df.copy()
    plot_df["Segment"] = plot_df[cluster_col].map(names) if names else plot_df[cluster_col].astype(str)
    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Segment",
        opacity=0.75,
        color_discrete_sequence=list((color_map or ISOKO_COLORS).values()),
    )
    if extra is not None and not extra.empty:
        extra_plot = extra.copy()
        extra_plot["Segment"] = extra_plot[cluster_col].map(names) if names else extra_plot[cluster_col].astype(str)
        fig.add_trace(
            go.Scatter(
                x=extra_plot["PC1"],
                y=extra_plot["PC2"],
                mode="markers",
                marker=dict(size=12, symbol="diamond", color="#B45309", line=dict(width=1, color="white")),
                name="New records",
            )
        )
    fig.update_traces(marker=dict(size=8), selector=dict(mode="markers"))
    return _style(fig, title)


def line_metric(df: pd.DataFrame, x: str, y: str, title: str, vline: float | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines+markers", line=dict(color=NAVY, width=2)))
    if vline is not None:
        fig.add_vline(x=vline, line_dash="dash", line_color=STEEL)
    fig.update_xaxes(title=x)
    fig.update_yaxes(title=y)
    return _style(fig, title)


def variance_chart(ratios: list[float], title: str, threshold: float = 0.80) -> go.Figure:
    pcs = [f"PC{i}" for i in range(1, len(ratios) + 1)]
    cumulative = pd.Series(ratios).cumsum()
    fig = go.Figure()
    fig.add_bar(x=pcs, y=[r * 100 for r in ratios], name="Individual %", marker_color=STEEL)
    fig.add_scatter(x=pcs, y=cumulative * 100, name="Cumulative %", mode="lines+markers", line=dict(color=NAVY))
    fig.add_hline(y=threshold * 100, line_dash="dash", line_color="#7A8EA3")
    fig.update_yaxes(title="Variance explained (%)")
    return _style(fig, title)


def heatmap_profile(profile: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=profile.values,
            x=list(profile.columns),
            y=[str(i) for i in profile.index],
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Mean"),
        )
    )
    return _style(fig, title)


def comparison_bars(labels: list[str], values_a: list[float], values_b: list[float], name_a: str, name_b: str, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(name=name_a, x=labels, y=values_a, marker_color=NAVY)
    fig.add_bar(name=name_b, x=labels, y=values_b, marker_color="#8AA0B5")
    fig.update_layout(barmode="group")
    return _style(fig, title)


ISOKO_COLOR_MAP = ISOKO_COLORS
FINANCIAL_COLOR_MAP = FINANCIAL_COLORS
