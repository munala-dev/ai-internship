"""Sales Dashboard - Part 7: richer sidebar, styled tables, quick insights."""
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts without opening a window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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

# One shared color palette for all charts (indigo, amber, green, red, violet, cyan)
COLORS = ["#4F46E5", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#06B6D4"]

# How the Data Preview table shows each column
PREVIEW_CONFIG = {
    "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
    "Units_Sold": st.column_config.NumberColumn("Units Sold", format="%.0f"),
    "Unit_Price": st.column_config.NumberColumn("Unit Price", format="$%.2f"),
    "Revenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
    "Profit": st.column_config.NumberColumn("Profit", format="$%.2f"),
}

# Chart style: clean grid, no top/right lines, bold left-aligned titles
sns.set_theme(
    style="whitegrid",
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#D1D5DB",
        "grid.color": "#E5E7EB",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": "#374151",
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
    },
)

# ---------- Page style (CSS) ----------
PAGE_CSS = """
<style>
/* Page spacing */
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
footer { visibility: hidden; }

/* Hero banner with a slide-in animation and a floating circle */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #06B6D4 100%);
    border-radius: 18px;
    padding: 30px 36px;
    margin-bottom: 22px;
    box-shadow: 0 10px 28px rgba(79, 70, 229, 0.28);
    animation: slideDown 0.7s ease-out both;
}
.hero::after {
    content: ""; position: absolute; right: -50px; top: -60px;
    width: 230px; height: 230px; border-radius: 50%;
    background: rgba(255, 255, 255, 0.13);
    animation: floaty 6s ease-in-out infinite;
}
.hero > * { position: relative; z-index: 1; }
.hero-title {
    font-size: 2.2rem; font-weight: 800; color: #FFFFFF;
    letter-spacing: -0.5px; line-height: 1.2; margin: 0 0 6px 0;
}
.hero-sub { font-size: 1.02rem; color: rgba(255, 255, 255, 0.92); margin: 0; }
.hero-badge {
    display: inline-block; margin-top: 16px; padding: 5px 14px;
    border-radius: 999px; background: rgba(255, 255, 255, 0.2);
    color: #FFFFFF; font-size: 0.8rem; font-weight: 600; letter-spacing: 0.03em;
}

/* Section headings with an accent bar */
.section {
    font-size: 1.3rem; font-weight: 700; line-height: 1.2;
    margin: 30px 0 4px 0; padding-left: 12px;
    border-left: 5px solid #4F46E5;
    animation: fadeUp 0.6s ease-out both;
}
.section-hint { opacity: 0.7; font-size: 0.92rem; margin: 0 0 14px 17px; }

/* Small pills (row count, date range, ...) */
.chip {
    display: inline-block; padding: 4px 14px; border-radius: 999px;
    background: rgba(79, 70, 229, 0.12); border: 1px solid rgba(79, 70, 229, 0.35);
    font-size: 0.85rem; font-weight: 600; margin: 0 8px 6px 0;
}

/* KPI cards: equal size, accent edge, hover lift */
[data-testid="stMetric"] {
    background: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-left: 5px solid #4F46E5;
    border-radius: 14px;
    padding: 16px 20px;
    min-height: 108px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: fadeUp 0.6s ease-out both;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12);
}
[data-testid="stMetricLabel"] p { font-weight: 600; font-size: 0.92rem; opacity: 0.8; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    font-weight: 800; font-size: 1.9rem;
}

/* Quick insight cards */
.insight {
    background: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-top: 4px solid #8B5CF6;
    border-radius: 14px; padding: 14px 18px; min-height: 108px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: fadeUp 0.6s ease-out both;
}
.insight:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12); }
.insight-label {
    font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; opacity: 0.7;
}
.insight-value { font-size: 1.45rem; font-weight: 800; margin: 4px 0 2px 0; }
.insight-sub { font-size: 0.85rem; opacity: 0.75; }

/* Tabs */
div[data-baseweb="tab-list"] { gap: 6px; }
button[data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 18px; }
button[data-baseweb="tab"] p { font-weight: 600; font-size: 1rem; }
button[data-baseweb="tab"][aria-selected="true"] { background: rgba(79, 70, 229, 0.12); }

/* Tables, alerts and bordered boxes */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 12px; overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }

/* Sidebar */
[data-testid="stSidebar"] > div:first-child { border-right: 1px solid rgba(128, 128, 128, 0.2); }
.brand {
    display: flex; align-items: center; gap: 12px;
    padding: 4px 2px 14px 2px; margin-bottom: 8px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
}
.brand-logo {
    width: 44px; height: 44px; border-radius: 12px; font-size: 1.4rem;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    box-shadow: 0 6px 14px rgba(79, 70, 229, 0.35);
}
.brand-name { font-weight: 800; font-size: 1.1rem; line-height: 1.15; }
.brand-sub { font-size: 0.78rem; opacity: 0.65; }
.side-title {
    font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.09em; color: #6366F1; margin: 0 0 8px 0;
}
.source {
    border-radius: 10px; padding: 10px 12px; margin-top: 8px;
    background: rgba(79, 70, 229, 0.10); border: 1px solid rgba(79, 70, 229, 0.30);
}
.source-name { font-weight: 700; font-size: 0.9rem; word-break: break-word; }
.source-meta { font-size: 0.8rem; opacity: 0.75; margin-top: 2px; }
[data-testid="stSidebar"] label p { font-weight: 600; font-size: 0.9rem; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div { border-radius: 10px; }
[data-testid="stSidebar"] [data-baseweb="tag"] { background-color: #4F46E5; border-radius: 8px; }
[data-testid="stSidebar"] [data-baseweb="tag"] span { color: #FFFFFF; }
[data-testid="stFileUploaderDropzone"] {
    border-radius: 12px; border: 1.5px dashed rgba(79, 70, 229, 0.55);
}
[data-testid="stSidebar"] [data-testid="stButton"] button,
[data-testid="stDownloadButton"] button {
    width: 100%; border-radius: 10px; font-weight: 600;
}

/* Footer text */
.footer { text-align: center; opacity: 0.6; font-size: 0.85rem; margin-top: 36px; }

/* Animations */
@keyframes slideDown {
    from { opacity: 0; transform: translateY(-16px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes floaty {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(16px); }
}
/* Be kind to people who turn animations off in their system */
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}
</style>
"""
st.markdown(PAGE_CSS, unsafe_allow_html=True)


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


def safe_html(text):
    """Make text safe to put inside HTML (also stops $...$ turning into math)."""
    return html.escape(str(text)).replace("$", "&#36;")


# ---------- Layout helpers ----------
def show_hero(badge_text):
    """Big banner at the top of the page."""
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">📊 Sales Data Dashboard</div>
            <p class="hero-sub">Explore revenue, profit and trends with interactive charts.</p>
            <span class="hero-badge">{safe_html(badge_text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, hint=""):
    """A bold section heading with an accent bar and an optional hint line."""
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)
    if hint:
        st.markdown(f'<div class="section-hint">{hint}</div>', unsafe_allow_html=True)


def side_title(icon, text):
    """Small uppercase title at the top of a sidebar card."""
    st.markdown(f'<div class="side-title">{icon} {text}</div>', unsafe_allow_html=True)


def source_card(name, data):
    """Sidebar box showing which data is loaded."""
    st.markdown(
        f"""
        <div class="source">
            <div class="source-name">{safe_html(name)}</div>
            <div class="source-meta">{len(data):,} rows · {data.shape[1]} columns</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_chips(data, full_data, group_col, active_filters):
    """A row of small pills with the current state of the dashboard."""
    parts = [f"Showing {len(data):,} of {len(full_data):,} rows"]
    valid = data["Date"].dropna()
    if not valid.empty:
        parts.append(f"{valid.min():%d %b %Y} to {valid.max():%d %b %Y}")
    parts.append(f"Grouped by {group_col}")
    parts.append(f"{active_filters} active filter(s)")
    chips = "".join(f'<span class="chip">{safe_html(p)}</span>' for p in parts)
    st.markdown(chips, unsafe_allow_html=True)


def chart_card(draw_function, *args):
    """Put one chart inside a bordered box so the grid lines up."""
    with st.container(border=True):
        draw_function(*args)


def show_kpis(data):
    """Four headline numbers at the top of the page."""
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("💰 Total Revenue", money(data["Revenue"].sum()),
              help="Sum of Revenue for the rows shown.")
    k2.metric("📈 Total Profit", money(data["Profit"].sum()),
              help="Sum of Profit. Empty cells are skipped.")
    # Each row is one order, so the average order value = mean of Revenue
    k3.metric("🧾 Average Order Value", money(data["Revenue"].mean()),
              help="Average Revenue per row (one row = one order).")
    k4.metric("📦 Total Units Sold", f"{int(data['Units_Sold'].sum()):,}",
              help="Sum of Units_Sold. Empty cells are skipped.")


def insight_card(column, label, value, sub):
    """One small insight box inside a column."""
    column.markdown(
        f"""
        <div class="insight">
            <div class="insight-label">{safe_html(label)}</div>
            <div class="insight-value">{safe_html(value)}</div>
            <div class="insight-sub">{safe_html(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_insights(data, group_col):
    """Three quick facts: top group, best month, profit margin."""
    c1, c2, c3 = st.columns(3)

    # 1) The group with the most revenue
    totals = data.groupby(group_col)["Revenue"].sum()
    if totals.empty:
        top_value, top_sub = "N/A", "No groups found"
    else:
        all_revenue = totals.sum()
        share = f"{totals.max() / all_revenue * 100:.1f}% of revenue" if all_revenue > 0 else "share not available"
        top_value, top_sub = str(totals.idxmax()), f"{money(totals.max())} · {share}"
    insight_card(c1, f"Top {group_col}", top_value, top_sub)

    # 2) The month with the most revenue
    dated = data.dropna(subset=["Date"])
    if dated.empty:
        month_value, month_sub = "N/A", "No valid dates"
    else:
        monthly = dated.groupby(dated["Date"].dt.to_period("M"))["Revenue"].sum()
        month_value = monthly.idxmax().strftime("%B %Y")
        month_sub = f"{money(monthly.max())} revenue"
    insight_card(c2, "Best month", month_value, month_sub)

    # 3) Profit margin = profit / revenue (only rows that have a profit value)
    has_profit = data["Profit"].notna()
    revenue_with_profit = data.loc[has_profit, "Revenue"].sum()
    if revenue_with_profit > 0:
        margin_value = f"{data['Profit'].sum() / revenue_with_profit * 100:.1f}%"
        margin_sub = "Profit divided by revenue"
    else:
        margin_value, margin_sub = "N/A", "No profit values"
    insight_card(c3, "Profit margin", margin_value, margin_sub)


# ---------- Table helpers ----------
def make_stats_table(data):
    """Count, total, average, minimum and maximum for each numeric column."""
    stats = data[NUMERIC_COLS].agg(["count", "sum", "mean", "min", "max"]).T
    stats.columns = ["Count", "Total", "Average", "Minimum", "Maximum"]
    stats.index.name = "Column"
    return stats.round(2)


def show_stats_table(data):
    """Show the statistics table with thousands separators."""
    styled = (
        make_stats_table(data).style
        .format("{:,.2f}", na_rep="N/A")
        .format("{:,.0f}", subset=["Count"])
    )
    st.dataframe(styled)


def group_table(data, group_col):
    """Revenue, share, profit and order count for each group, biggest first."""
    table = data.groupby(group_col).agg(
        **{
            "Total Revenue": ("Revenue", "sum"),
            "Average Revenue": ("Revenue", "mean"),
            "Total Profit": ("Profit", "sum"),
            "Orders": ("Revenue", "count"),
        }
    )
    table = table.sort_values("Total Revenue", ascending=False)
    total = table["Total Revenue"].sum()
    table["Revenue Share (%)"] = table["Total Revenue"] / total * 100 if total else 0.0
    columns = ["Total Revenue", "Revenue Share (%)", "Average Revenue", "Total Profit", "Orders"]
    return table[columns].round(2)


def show_group_table(table):
    """Show a group table with progress bars for revenue and share."""
    if table.empty:
        st.info("No groups to show.")
        return
    top = float(table["Total Revenue"].max())
    if top <= 0:
        top = 1.0  # avoids a zero-width progress bar
    st.dataframe(
        table,
        column_config={
            "Total Revenue": st.column_config.ProgressColumn(
                "Total Revenue", format="$%.2f", min_value=0.0, max_value=top),
            "Revenue Share (%)": st.column_config.ProgressColumn(
                "Revenue Share (%)", format="%.1f", min_value=0.0, max_value=100.0),
            "Average Revenue": st.column_config.NumberColumn(format="$%.2f"),
            "Total Profit": st.column_config.NumberColumn(format="$%.2f"),
            "Orders": st.column_config.NumberColumn(format="%d"),
        },
    )


def show_describe(data):
    """Show describe() with thousands separators (count as a whole number)."""
    summary = data[NUMERIC_COLS].describe().round(2)
    styled = (
        summary.style
        .format("{:,.2f}", na_rep="N/A")
        .format("{:,.0f}", subset=pd.IndexSlice[["count"], :])
    )
    st.dataframe(styled)


def make_missing_table(data):
    """One row per column: how many cells are empty."""
    counts = data.isna().sum()
    percent = (counts / len(data) * 100).round(1)
    return pd.DataFrame(
        {
            "Column": counts.index,
            "Missing Cells": counts.values,
            "Missing (%)": percent.values,
            "Status": ["✅ Complete" if n == 0 else "⚠️ Has gaps" for n in counts.values],
        }
    )


def show_missing_table(data):
    """Show the missing-values table with a percent bar."""
    st.dataframe(
        make_missing_table(data),
        hide_index=True,
        column_config={
            "Missing Cells": st.column_config.NumberColumn(format="%d"),
            "Missing (%)": st.column_config.ProgressColumn(
                "Missing (%)", format="%.1f", min_value=0.0, max_value=100.0),
        },
    )


# ---------- Filter helpers ----------
def filter_by_dates(data, picked, first_day, last_day):
    """Keep rows inside the picked (start, end) range. Ignore half-finished picks."""
    if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
        st.info("Pick an end date to finish the date range.")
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


def reset_filters():
    """Button action: a new number makes every filter widget start fresh."""
    st.session_state["reset_count"] += 1


# ---------- Chart helpers ----------
def show_fig(fig):
    """Show a chart in Streamlit, then close it to free memory."""
    fig.tight_layout()  # stops labels from being cut off
    st.pyplot(fig)
    plt.close(fig)


def thousands(ax):
    """Write the y-axis numbers with thousands separators (12,000)."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:,.0f}"))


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
    bars = ax.bar(totals.index.astype(str), totals.values,
                  color=COLORS[0], width=0.65, label="Total revenue")
    if len(totals) <= 6:  # value labels only when there is room
        ax.bar_label(bars, labels=[f"${v:,.0f}" for v in totals.values],
                     fontsize=8, padding=3)
    ax.margins(y=0.12)  # headroom for the labels
    ax.set_title(f"Revenue by {group_col}")
    ax.set_xlabel(group_col)
    ax.set_ylabel("Revenue ($)")
    ax.tick_params(axis="x", rotation=45)  # rotate crowded labels
    for label in ax.get_xticklabels():
        label.set_ha("right")
    thousands(ax)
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
    for i, group in enumerate(monthly.columns):
        ax.plot(labels, monthly[group].values, marker="o", markersize=4,
                linewidth=2, color=COLORS[i % len(COLORS)], label=str(group))
    ax.set_title(f"Monthly Revenue Trend by {group_col}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.tick_params(axis="x", rotation=45)
    thousands(ax)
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
        colors=COLORS[: len(totals)],
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 9, "color": "white", "weight": "bold"},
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
    sns.histplot(values, bins=20, color=COLORS[2], edgecolor="white", ax=ax, label=column)
    ax.axvline(values.mean(), color=COLORS[3], linestyle="--", linewidth=2,
               label=f"Mean = {values.mean():,.2f}")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of orders")
    ax.legend()
    show_fig(fig)


# ---------- Sidebar: brand header ----------
if "reset_count" not in st.session_state:
    st.session_state["reset_count"] = 0

st.sidebar.markdown(
    """
    <div class="brand">
        <div class="brand-logo">📊</div>
        <div>
            <div class="brand-name">Sales Dashboard</div>
            <div class="brand-sub">Interactive data explorer</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar: data source ----------
with st.sidebar.container(border=True):
    side_title("📁", "Data source")
    uploaded = st.file_uploader("Upload your own CSV (optional)", type="csv")

    df = None
    if uploaded is not None:
        df, error_message = load_uploaded(uploaded.getvalue())
        if df is None:
            st.error(error_message + " Showing the sample data instead.")

    if df is not None:
        source_name = uploaded.name
        badge = f"Your uploaded file: {uploaded.name}"
        st.success("Using your uploaded CSV.")
    else:
        df = load_data(DATA_FILE)
        source_name = "Sample sales data (simulated)"
        badge = "SAMPLE DATA · simulated, not real sales"
        st.info("This dashboard uses SAMPLE / SIMULATED sales data for 2024.")
    source_card(source_name, df)

# ---------- Title banner ----------
show_hero(badge)

# ---------- Sidebar: chart choices ----------
with st.sidebar.container(border=True):
    side_title("🎛️", "Chart options")
    group_col = st.selectbox("Group charts by", GROUP_OPTIONS)
    hist_col = st.selectbox("Histogram column", NUMERIC_COLS, index=2)
    st.caption(
        "'Group charts by' changes the bar, line and pie charts. "
        "'Histogram column' changes the histogram."
    )

# ---------- Sidebar: filters ----------
# Work on a copy so the cached data is never changed
data = df.copy()
date_changed = False
key_suffix = f"{source_name}_{st.session_state['reset_count']}"  # new suffix = fresh widgets

with st.sidebar.container(border=True):
    side_title("🔎", "Filters")
    st.caption("Filters change everything on the page: KPI cards, charts, tables and the CSV download.")

    valid_dates = data["Date"].dropna()
    if valid_dates.empty:
        st.info("No valid dates in this file, so the date filter is off.")
    else:
        first_day = valid_dates.min().date()
        last_day = valid_dates.max().date()
        picked = st.date_input(
            "Date range", value=(first_day, last_day),
            min_value=first_day, max_value=last_day,
            key=f"dates_{key_suffix}",
        )
        data = filter_by_dates(data, picked, first_day, last_day)
        date_changed = (
            isinstance(picked, (tuple, list))
            and len(picked) == 2
            and tuple(picked) != (first_day, last_day)
        )

    all_regions = sorted(df["Region"].dropna().astype(str).unique())
    chosen_regions = st.multiselect(
        "Region", all_regions, default=all_regions, key=f"regions_{key_suffix}")
    data = filter_by_values(data, "Region", chosen_regions, all_regions)

    all_categories = sorted(df["Category"].dropna().astype(str).unique())
    chosen_categories = st.multiselect(
        "Category", all_categories, default=all_categories, key=f"categories_{key_suffix}")
    data = filter_by_values(data, "Category", chosen_categories, all_categories)

    status_slot = st.empty()  # filled in below, once we know how many filters are active
    st.button("↺ Reset all filters", on_click=reset_filters)

active_filters = (
    int(date_changed)
    + int(set(chosen_regions) != set(all_regions))
    + int(set(chosen_categories) != set(all_categories))
)
status_slot.caption(f"Active filters: {active_filters}")

# Work on a fresh copy after filtering
data = data.copy()

# Stop early if the filters left nothing (the Reset button above still works)
if data.empty:
    st.warning("No rows match your filters. Try a wider date range or select more values.")
    st.stop()

# ---------- Sidebar: download ----------
with st.sidebar.container(border=True):
    side_title("⬇️", "Export")
    st.download_button(
        "Download filtered data as CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="filtered_sales_data.csv",
        mime="text/csv",
    )
    st.caption(f"Exports the {len(data):,} rows currently shown.")

show_chips(data, df, group_col, active_filters)

# Report any dates that could not be understood
bad_dates = int(data["Date"].isna().sum())
if bad_dates > 0:
    st.warning(f"{bad_dates} rows have an invalid Date and are left out of the date-based charts.")

# ---------- KPI cards ----------
section("Key metrics", "Headline numbers for the rows that match your filters.")
show_kpis(data)

# ---------- Quick insights ----------
section("Quick insights", "Three facts worked out from the rows currently shown.")
show_insights(data, group_col)

# ---------- Charts (2x2 grid) ----------
section("Charts", "Change the grouping and histogram column in the sidebar.")

# Tell the user if the chosen histogram column has empty cells
missing_in_hist = int(data[hist_col].isna().sum())
if missing_in_hist > 0:
    st.info(f"{missing_in_hist} empty cell(s) in '{hist_col}' were skipped in the histogram.")

top_left, top_right = st.columns(2)
bottom_left, bottom_right = st.columns(2)

with top_left:
    chart_card(bar_chart, data, group_col)
with top_right:
    chart_card(line_chart, data, group_col)
with bottom_left:
    chart_card(pie_chart, data, group_col)
with bottom_right:
    chart_card(histogram, data, hist_col)

# ---------- Tabs ----------
section("Explore the data", "Preview the rows, read the statistics, or check for missing values.")
tab_preview, tab_stats, tab_summary = st.tabs(
    ["Data Preview", "Statistics", "Summary"]
)

with tab_preview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total records (rows)", f"{len(data):,}")
    c2.metric("Total columns", data.shape[1])
    c3.metric("Empty cells", int(data.isna().sum().sum()))
    rows_to_show = st.select_slider("Rows to show", options=[5, 10, 25, 50, 100], value=5)
    st.subheader(f"First {rows_to_show} rows")
    st.dataframe(data.head(rows_to_show), hide_index=True, column_config=PREVIEW_CONFIG)
    st.caption("Empty cells in the data appear blank in the table.")

with tab_stats:
    st.subheader("Key numbers (empty cells are skipped)")
    show_stats_table(data)

    # One table under the other, so each gets the full page width
    st.subheader("Revenue by Category")
    show_group_table(group_table(data, "Category"))

    st.subheader("Revenue by Region")
    show_group_table(group_table(data, "Region"))

with tab_summary:
    missing_counts = data.isna().sum()
    missing_total = int(missing_counts.sum())
    completeness = (1 - missing_total / data.size) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Missing cells", missing_total)
    m2.metric("Columns with gaps", int((missing_counts > 0).sum()))
    m3.metric("Data completeness", f"{completeness:.1f}%",
              help="Share of all cells that are not empty.")

    st.subheader("Summary of numeric columns (describe)")
    show_describe(data)

    st.subheader("Missing values per column")
    show_missing_table(data)
    if missing_total == 0:
        st.info("No missing values found.")
    else:
        st.info("Empty cells are skipped when totals and averages are calculated.")

st.markdown(
    '<div class="footer">Sample data for learning purposes · Built with Streamlit by munala-dev</div>',
    unsafe_allow_html=True,
)