"""Sales Dashboard - Part 3: KPI cards, statistics, and 4 charts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# This MUST be the first Streamlit command in the file
st.set_page_config(page_title="Sales Dashboard", page_icon="📊", layout="wide")

# Path built from this script's own location, so it works anywhere
DATA_FILE = Path(__file__).parent / "sales_data.csv"

# Numeric columns we calculate statistics for
NUMERIC_COLS = ["Units_Sold", "Unit_Price", "Revenue", "Profit"]

MAX_SLICES = 6  # pie charts with more slices get the small ones grouped as "Other"
sns.set_theme(style="whitegrid")


@st.cache_data
def load_data(path):
    """Read the CSV once and turn the Date text into real dates."""
    df = pd.read_csv(path)
    # errors="coerce" turns bad dates into NaT (empty) instead of crashing
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def money(value):
    """Format a number as money, or N/A if it is empty."""
    if pd.isna(value):
        return "N/A"
    return f"${value:,.2f}"


def show_kpis(data):
    """Four headline numbers at the top of the page."""
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Revenue", money(data["Revenue"].sum()))
    k2.metric("Total Profit", money(data["Profit"].sum()))
    # Each row is one order, so the average order value = mean of Revenue
    k3.metric("Average Order Value", money(data["Revenue"].mean()))
    k4.metric("Total Units Sold", f"{int(data['Units_Sold'].sum()):,}")


def make_stats_table(data):
    """Total, average, minimum and maximum for each numeric column."""
    stats = data[NUMERIC_COLS].agg(["sum", "mean", "min", "max"]).T
    stats.columns = ["Total", "Average", "Minimum", "Maximum"]
    return stats.round(2)


def group_table(data, group_col):
    """Revenue, profit and order count for each group, biggest first."""
    table = data.groupby(group_col).agg(
        Total_Revenue=("Revenue", "sum"),
        Average_Revenue=("Revenue", "mean"),
        Total_Profit=("Profit", "sum"),
        Orders=("Revenue", "count"),
    )
    return table.sort_values("Total_Revenue", ascending=False).round(2)


# ---------- Chart helpers ----------
def show_fig(fig):
    """Show a chart in Streamlit, then close it to free memory."""
    fig.tight_layout()  # stops labels from being cut off
    st.pyplot(fig)
    plt.close(fig)


def bar_chart(data, group_col):
    """Bar chart: total revenue for each group."""
    totals = data.groupby(group_col)["Revenue"].sum().sort_values(ascending=False)
    if totals.empty:
        st.info("No revenue data to draw the bar chart.")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(totals.index.astype(str), totals.values, color="#4C78A8", label="Total revenue")
    ax.set_title(f"Revenue by {group_col}")
    ax.set_xlabel(group_col)
    ax.set_ylabel("Revenue ($)")
    ax.tick_params(axis="x", rotation=30)  # rotate crowded labels
    ax.legend()
    show_fig(fig)


def line_chart(data):
    """Line chart: total revenue for each month of the year."""
    dated = data.dropna(subset=["Date"]).copy()
    if dated.empty:
        st.info("No valid dates, so the monthly trend cannot be drawn.")
        return
    dated["Month"] = dated["Date"].dt.to_period("M")
    monthly = dated.groupby("Month")["Revenue"].sum().sort_index()  # sorted by date
    labels = [period.strftime("%b %Y") for period in monthly.index]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(labels, monthly.values, marker="o", color="#F58518", label="Monthly revenue")
    ax.set_title("Monthly Revenue Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    show_fig(fig)


def pie_chart(data, group_col):
    """Pie chart: each group's share of total revenue."""
    totals = data.groupby(group_col)["Revenue"].sum()
    totals = totals[totals > 0].sort_values(ascending=False)  # pies need positive values
    if totals.empty:
        st.info("No positive revenue to draw the pie chart.")
        return
    # Too many slices are hard to read: keep the biggest, group the rest as "Other"
    if len(totals) > MAX_SLICES:
        top = totals.iloc[: MAX_SLICES - 1]
        other = pd.Series({"Other": totals.iloc[MAX_SLICES - 1 :].sum()})
        totals = pd.concat([top, other])
    fig, ax = plt.subplots(figsize=(6, 4))
    wedges, _texts, _pcts = ax.pie(
        totals.values,
        autopct="%1.1f%%",
        startangle=90,
        colors=sns.color_palette("Set2", len(totals)),
    )
    ax.set_title(f"Revenue Share by {group_col}")
    ax.legend(wedges, totals.index.astype(str), title=group_col,
              loc="center left", bbox_to_anchor=(1, 0.5))
    ax.axis("equal")  # keeps the pie round
    show_fig(fig)


def histogram(data, column):
    """Histogram: how the values of one numeric column are spread out."""
    values = data[column].dropna()
    if values.empty:
        st.info(f"Column '{column}' has no values, so no histogram can be drawn.")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(values, bins=20, color="#54A24B", ax=ax, label=column)
    ax.axvline(values.mean(), color="red", linestyle="--", label=f"Mean = {values.mean():,.2f}")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of orders")
    ax.legend()
    show_fig(fig)


# ---------- Title ----------
st.title("📊 Sales Data Dashboard")
st.caption("Built with SAMPLE (simulated) data, not real sales.")

# ---------- Sidebar ----------
st.sidebar.header("About this data")
st.sidebar.info("This dashboard uses SAMPLE / SIMULATED sales data for 2024.")

# ---------- Load data ----------
df = load_data(DATA_FILE)

# Report any dates that could not be understood
bad_dates = int(df["Date"].isna().sum())
if bad_dates > 0:
    st.warning(f"{bad_dates} rows have an invalid Date and may be left out of charts.")

# ---------- KPI cards ----------
show_kpis(df)
st.divider()

# ---------- Charts (2x2 grid) ----------
st.subheader("Charts")
top_left, top_right = st.columns(2)
bottom_left, bottom_right = st.columns(2)

with top_left:
    bar_chart(df, "Category")
with top_right:
    line_chart(df)
with bottom_left:
    pie_chart(df, "Region")
with bottom_right:
    histogram(df, "Revenue")

st.divider()

# ---------- Tabs ----------
tab_preview, tab_stats, tab_summary = st.tabs(
    ["Data Preview", "Statistics", "Summary"]
)

with tab_preview:
    c1, c2 = st.columns(2)
    c1.metric("Total records (rows)", len(df))
    c2.metric("Total columns", df.shape[1])
    st.subheader("First 5 rows")
    st.dataframe(df.head())

with tab_stats:
    st.subheader("Key numbers (empty cells are skipped)")
    st.dataframe(make_stats_table(df))

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Revenue by Category")
        st.dataframe(group_table(df, "Category"))
    with g2:
        st.subheader("Revenue by Region")
        st.dataframe(group_table(df, "Region"))

with tab_summary:
    st.subheader("Summary of numeric columns (describe)")
    st.dataframe(df.describe().round(2))

    st.subheader("Missing values per column")
    missing = df.isna().sum().rename("Missing cells").to_frame()
    st.dataframe(missing)
    if missing["Missing cells"].sum() == 0:
        st.info("No missing values found.")
    else:
        st.info("Empty cells are skipped when totals and averages are calculated.")