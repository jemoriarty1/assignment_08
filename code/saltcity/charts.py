"""
charts.py — every chart on the dashboard, built by a function that RETURNS it.

Returning the chart (instead of drawing it on the page) keeps the dashboard short
and lets the tests look inside each one: how many cells, traces or markers it has.

    seaborn / matplotlib (Lesson 6-1)   make_heatmap, make_violin   -> Figure
    Folium (Lesson 6-2)                 make_shop_map               -> folium.Map
    Plotly (Lesson 6-3)                 make_trend                  -> plotly Figure
    choropleth (Lesson 6-4)             make_choropleth             -> plotly Figure
"""

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.figure import Figure

from .settings import REASON_COLORS, REASONS, SYRACUSE


def make_heatmap(table: pd.DataFrame, title: str) -> Figure:
    """A seaborn heatmap of `table` (busy_table or reason_table), one cell per value."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    sns.heatmap(table, ax=ax, cmap="YlOrBr", linewidths=0.5)
    ax.set_title(title)
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("")
    return fig


def make_violin(frame: pd.DataFrame, by: str = "shop") -> Figure:
    """Violins of order `total`, one per value of the column `by` — how much
    people spend at each shop (`by="shop"`), or on each kind of visit
    (`by="reason"`)."""
    present = set(frame[by].dropna().unique())
    if by == "reason":
        order = [reason for reason in REASONS if reason in present]
    else:
        order = sorted(present)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.violinplot(data=frame, x=by, y="total", order=order, ax=ax, cut=0)
    ax.set_title(f"What an order comes to, by {by}")
    ax.set_ylabel("Order total ($)")
    return fig


def make_trend(monthly: pd.DataFrame, by: str = "shop",
               value: str = "sales") -> go.Figure:
    """An interactive line chart of `value` by month, one line per value of `by`."""
    colors = REASON_COLORS if by == "reason" else None
    return px.line(monthly, x="month", y=value, color=by, markers=True,
                   color_discrete_map=colors,
                   title=f"Monthly {value}, by {by}")


def make_shop_map(shops: pd.DataFrame, orders: pd.DataFrame) -> folium.Map:
    """A Folium map of our shops and the rivals."""
    shop_map = folium.Map(location=SYRACUSE, zoom_start=12)
    revenue = orders.groupby("shop")["total"].sum()
    largest = revenue.max() if len(revenue) else 0

    for row in shops.itertuples():
        if row.kind == "ours":
            sales = float(revenue.get(row.shop, 0.0))
            radius = 6 + 18 * sales / largest if largest else 6
            folium.CircleMarker(
                location=[row.lat, row.lon],
                radius=radius,
                color="green", fill=True, fill_color="green", fill_opacity=0.6,
                popup=f"{row.shop}: ${sales:,.0f}",
                tooltip=row.shop,
            ).add_to(shop_map)
        else:
            folium.Marker(
                location=[row.lat, row.lon],
                icon=folium.Icon(color="red"),
                popup=row.shop,
                tooltip=row.shop,
            ).add_to(shop_map)
    return shop_map


def make_choropleth(zips: gpd.GeoDataFrame, table: pd.DataFrame, column: str,
                    title: str, shops: pd.DataFrame | None = None) -> go.Figure:
    """A choropleth map: each ZIP filled by `table[column]` (ZIPs missing from
    `table` count as 0)."""
    values = zips[["zip"]].merge(table[["zip", column]], on="zip", how="left")
    values[column] = values[column].fillna(0)

    fig = px.choropleth_map(
        values, geojson=zips.__geo_interface__,
        locations="zip", featureidkey="properties.zip", color=column,
        color_continuous_scale="Oranges", map_style="open-street-map",
        center={"lat": 43.06, "lon": -76.14}, zoom=9.5, opacity=0.75,
        title=title,
    )
    if shops is not None:
        fig.add_scattermap(
            lat=shops["lat"], lon=shops["lon"], text=shops["shop"],
            mode="markers",
            marker={"size": 11,
                    "color": shops["kind"].map({"ours": "green", "rival": "red"})},
            name="shops",
        )
    return fig


def close(fig: Figure) -> None:
    """Free a matplotlib Figure once Streamlit has drawn it.  *(Provided.)*"""
    plt.close(fig)
