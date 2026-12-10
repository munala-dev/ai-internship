"""Sales Dashboard - Part 5: filters, CSV download, CSV upload."""
import io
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
GROUP_OPTIONS = ["Region", "Category", "Product"]
# Every CSV (sample or uploaded) must have these columns
REQUIRED_COLS = ["Date", "Region", "Category", "Product"] + NUMERIC_COLS

MAX_SLICES = 6  # more groups than this: the small ones are combined as "Other"
sns.set_theme(style="whitegrid")


def prepare(df):
    """Turn Date into real dates and number columns into real numbers."""
    df = df.copy()
    # errors="coerce" turns bad values into empty cells instead of crashing
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


@st.cache_data
def load_data(path):
    """Read the sample CSV once (cached)."""
    return prepare(pd.read_csv(path))


@st.cache_data
def load_uploaded(file_bytes):
    """Read an uploaded CSV. Returns (data, error message)."""
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception:
        return None, "That file could not be read as a CSV."
    raw.columns = raw.columns.str.strip()  # remove stray spaces in headers
    missing_cols = [c for c in REQUIRED_COLS if c not in raw.columns]
    if missing_cols:
        return None, "Your CSV is missing these columns: " + ", ".join(missing_cols)
    if raw.empty:
        return None, "Your CSV has no rows."
    return prepare(raw), ""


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


# ---------- Filter helpers ----------
def filter_by_dates(data, picked, first_day, last_day):
    """Keep rows inside the picked (start, end) range. Ignore half-finished picks."""
    if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
        st.sidebar.info("Pick an end date to finish the date range.")
        return data
    start, end = picked
    if (start, end) == (first_day, last_day):
        return data  # full range: keep everything
    dates = data["Date"]
    keep = (dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end) + pd.Timedelta(days=1))
    return data[keep]


def filter_by_values(data, column, chosen, all_values):
    """Keep rows whose value is in the chosen list (skip if everything is chosen)."""
    if set(chosen) == set(all_values):
        return data
    return data[data[column].isin(chosen)]


# ---------- Chart helpers ----------
def show_fig(fig):
    """Show a chart in Streamlit, then close it to free memory."""
    fig.tight_layout()  # stops labels from being cut off
    st.pyplot(fig)
    plt.close(fig)


def add_group_label(data, group_col, max_groups):
    """Add a 'Group' column: the biggest groups keep their name, the rest become 'Other'."""
    data = data.copy()
    totals = data.groupby(group_col)["Revenue"].sum().sort_values(ascending=False)
    if len(totals) > max_groups:
        keep = list(totals.index[: max_groups - 1])
        data["Group"] = data[group_col].where(data[group_col].isin(keep), "Other")
    else:
        data["Group"] = data[group_col]
    return data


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
    ax.tick_params(axis="x", rotation=45)  # rotate crowded labels
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend()
    show_fig(fig)


def line_chart(data, group_col):
    """Line chart: monthly revenue, one line for each group."""
    dated = data.dropna(subset=["Date"]).copy()
    if dated.empty:
        st.info("No valid dates, so the monthly trend cannot be drawn.")
        return
    dated = add_group_label(dated, group_col, MAX_SLICES)
    dated["Month"] = dated["Date"].dt.to_period("M")
    # Rows = months (sorted by date), columns = groups
    monthly = dated.groupby(["Month", "Group"])["Revenue"].sum().unstack(fill_value=0)
    monthly = monthly.sort_index()
    labels = [period.strftime("%b %Y") for period in monthly.index]
    fig, ax = plt.subplots(figsize=(6, 4))
    for group in monthly.columns:
        ax.plot(labels, monthly[group].values, marker="o", label=str(group))
    ax.set_title(f"Monthly Revenue Trend by {group_col}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title=group_col, fontsize=8)
    show_fig(fig)


def pie_chart(data, group_col):
    """Pie chart: each group's share of total revenue."""
    labeled = add_group_label(data, group_col, MAX_SLICES)
    totals = labeled.groupby("Group")["Revenue"].sum()
    totals = totals[totals > 0].sort_values(ascending=False)  # pies need positive values
    if totals.empty:
        st.info("No positive revenue to draw the pie chart.")
        return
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

# ---------- Sidebar: data source ----------
st.sidebar.header("About this data")
uploaded = st.sidebar.file_uploader("Upload your own CSV (optional)", type="csv")

df = None
if uploaded is not None:
    df, error_message = load_uploaded(uploaded.getvalue())
    if df is None:
        st.sidebar.error(error_message + " Showing the sample data instead.")

if df is not None:
    st.caption(f"Showing your uploaded file: {uploaded.name}")
    st.sidebar.success("Using your uploaded CSV.")
else:
    df = load_data(DATA_FILE)
    st.caption("Built with SAMPLE (simulated) data, not real sales.")
    st.sidebar.info("This dashboard uses SAMPLE / SIMULATED sales data for 2024.")

# ---------- Sidebar: chart choices ----------
st.sidebar.header("Choose what to show")
group_col = st.sidebar.selectbox("Group charts by", GROUP_OPTIONS)
hist_col = st.sidebar.selectbox("Histogram column", NUMERIC_COLS, index=2)
st.sidebar.caption(
    "'Group charts by' changes the bar, line and pie charts. "
    "'Histogram column' changes the histogram."
)

# ---------- Sidebar: filters ----------
st.sidebar.header("Filters")
st.sidebar.caption(
    "Filters change everything on the page: KPI cards, charts, tables "
    "and the CSV download."
)

# Work on a copy so the cached data is never changed
data = df.copy()

valid_dates = data["Date"].dropna()
if valid_dates.empty:
    st.sidebar.info("No valid dates in this file, so the date filter is off.")
else:
    first_day = valid_dates.min().date()
    last_day = valid_dates.max().date()
    picked = st.sidebar.date_input(
        "Date range", value=(first_day, last_day),
        min_value=first_day, max_value=last_day,
    )
    data = filter_by_dates(data, picked, first_day, last_day)

all_regions = sorted(df["Region"].dropna().astype(str).unique())
chosen_regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)
data = filter_by_values(data, "Region", chosen_regions, all_regions)

all_categories = sorted(df["Category"].dropna().astype(str).unique())
chosen_categories = st.sidebar.multiselect("Category", all_categories, default=all_categories)
data = filter_by_values(data, "Category", chosen_categories, all_categories)

# Work on a fresh copy after filtering
data = data.copy()

# Stop early if the filters left nothing
if data.empty:
    st.warning("No rows match your filters. Try a wider date range or select more values.")
    st.stop()

# ---------- Sidebar: download ----------
st.sidebar.download_button(
    "Download filtered data as CSV",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="filtered_sales_data.csv",
    mime="text/csv",
)

st.caption(f"Showing {len(data):,} of {len(df):,} rows after filters.")

# Report any dates that could not be understood
bad_dates = int(data["Date"].isna().sum())
if bad_dates > 0:
    st.warning(f"{bad_dates} rows have an invalid Date and are left out of the date-based charts.")

# ---------- KPI cards ----------
show_kpis(data)
st.divider()

# ---------- Charts (2x2 grid) ----------
st.subheader("Charts")

# Tell the user if the chosen histogram column has empty cells
missing_in_hist = int(data[hist_col].isna().sum())
if missing_in_hist > 0:
    st.info(f"{missing_in_hist} empty cell(s) in '{hist_col}' were skipped in the histogram.")

top_left, top_right = st.columns(2)
bottom_left, bottom_right = st.columns(2)

with top_left:
    bar_chart(data, group_col)
with top_right:
    line_chart(data, group_col)
with bottom_left:
    pie_chart(data, group_col)
with bottom_right:
    histogram(data, hist_col)

st.divider()

# ---------- Tabs ----------
tab_preview, tab_stats, tab_summary = st.tabs(
    ["Data Preview", "Statistics", "Summary"]
)

with tab_preview:
    c1, c2 = st.columns(2)
    c1.metric("Total records (rows)", len(data))
    c2.metric("Total columns", data.shape[1])
    st.subheader("First 5 rows")
    st.dataframe(data.head())

with tab_stats:
    st.subheader("Key numbers (empty cells are skipped)")
    st.dataframe(make_stats_table(data))

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Revenue by Category")
        st.dataframe(group_table(data, "Category"))
    with g2:
        st.subheader("Revenue by Region")
        st.dataframe(group_table(data, "Region"))

with tab_summary:
    st.subheader("Summary of numeric columns (describe)")
    st.dataframe(data.describe().round(2))

    st.subheader("Missing values per column")
    missing = data.isna().sum().rename("Missing cells").to_frame()
    st.dataframe(missing)
    if missing["Missing cells"].sum() == 0:
        st.info("No missing values found.")
    else:
        st.info("Empty cells are skipped when totals and averages are calculated.")