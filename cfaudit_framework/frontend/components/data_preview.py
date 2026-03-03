"""Dataset preview helpers with optional AgGrid and quick distributions."""
from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from frontend.components.theme import get_plotly_theme

try:
    from st_aggrid import AgGrid, GridOptionsBuilder

    _HAS_AGGRID = True
except Exception:
    _HAS_AGGRID = False

try:
    import plotly.express as px

    _HAS_PLOTLY = True
except Exception:
    _HAS_PLOTLY = False


def _render_aggrid(df: pd.DataFrame, *, key: str) -> None:
    if not _HAS_AGGRID:
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_pagination(enabled=True, paginationPageSize=15)
    gb.configure_default_column(resizable=True, sortable=True, filter=True)
    gb.configure_grid_options(domLayout="normal")
    AgGrid(
        df,
        gridOptions=gb.build(),
        fit_columns_on_grid_load=False,
        height=360,
        theme="streamlit",
        key=key,
    )


def _distribution_chart(df: pd.DataFrame, column: str) -> None:
    series = df[column].dropna()
    if series.empty:
        st.info("Selected column has no non-null values.")
        return

    if pd.api.types.is_numeric_dtype(series):
        if _HAS_PLOTLY:
            theme = get_plotly_theme()
            fig = px.histogram(
                x=pd.to_numeric(series, errors="coerce"),
                nbins=24,
                labels={"x": column, "y": "Count"},
                title=f"Distribution: {column}",
            )
            fig.update_layout(
                template=theme["template"],
                paper_bgcolor=theme["paper_bgcolor"],
                plot_bgcolor=theme["plot_bgcolor"],
                font={"color": theme["font_color"]},
                margin={"l": 20, "r": 20, "t": 36, "b": 20},
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            return

        hist = np.histogram(pd.to_numeric(series, errors="coerce").dropna(), bins=20)
        hist_df = pd.DataFrame({"bin": hist[1][:-1], "count": hist[0]})
        chart = alt.Chart(hist_df).mark_bar(color="#3B82F6").encode(x="bin:Q", y="count:Q").properties(height=300)
        st.altair_chart(chart, use_container_width=True)
        return

    counts = series.astype(str).value_counts(dropna=False).head(20).rename_axis("value").reset_index(name="count")
    if _HAS_PLOTLY:
        theme = get_plotly_theme()
        fig = px.bar(counts, x="value", y="count", title=f"Top Categories: {column}")
        fig.update_layout(
            template=theme["template"],
            paper_bgcolor=theme["paper_bgcolor"],
            plot_bgcolor=theme["plot_bgcolor"],
            font={"color": theme["font_color"]},
            margin={"l": 20, "r": 20, "t": 36, "b": 20},
            xaxis_title=column,
            yaxis_title="Count",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return

    chart = (
        alt.Chart(counts)
        .mark_bar(color="#10B981")
        .encode(x=alt.X("value:N", sort="-y"), y=alt.Y("count:Q"))
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def render_data_preview(df: pd.DataFrame, *, key_prefix: str, preview_rows: int = 1000) -> None:
    """Render preview tab with AgGrid and a column-distribution analysis tab."""
    preview, dist = st.tabs(["Data Preview", "Column Distributions"])

    with preview:
        if df.empty:
            st.info("No rows available.")
        else:
            _render_aggrid(df.head(preview_rows), key=f"{key_prefix}_aggrid")

    with dist:
        if df.empty:
            st.info("No rows available.")
        else:
            column = st.selectbox(
                "Distribution Column",
                options=list(df.columns),
                key=f"{key_prefix}_dist_col",
            )
            _distribution_chart(df, str(column))
