"""Sales Dashboard - Part 2: KPI cards, statistics, group-by, summary."""
from pathlib import Path

import pandas as pd
import streamlit as st

# This MUST be the first Streamlit command in the file
st.set_page_config(page_title="Sales Dashboard", page_icon="📊", layout="wide")

# Path built from this script's own location, so it works anywhere
DATA_FILE = Path(__file__).parent / "sales_data.csv"

# Numeric columns we calculate statistics for
NUMERIC_COLS = ["Units_Sold", "Unit_Price", "Revenue", "Profit"]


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