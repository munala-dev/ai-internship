from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import analysis  # reuses the functions from analysis.py (main() does not run on import)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = BASE_DIR / "students.csv"
REQUIRED_COLUMNS = ["Name", "Roll_No", "Class"] + list(analysis.SUBJECTS)

st.set_page_config(page_title="Student Marks Analysis", layout="wide")
st.title("Student Marks Analysis Dashboard")
st.caption(
    "Upload a marks CSV to see insights and charts. "
    "The built-in students.csv is SAMPLE / SIMULATED data."
)
st.write("Your CSV must have these columns: " + ", ".join(REQUIRED_COLUMNS))

uploaded = st.file_uploader("Upload your marks CSV", type=["csv"])
use_sample = st.checkbox("Or use the sample students.csv instead")


def read_input():
    """Return a raw DataFrame from the upload or the sample, or None."""
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if use_sample:
        return pd.read_csv(SAMPLE_FILE)
    return None


def chart_percentages(df):
    data = df.sort_values("Percentage", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(data["Name"], data["Percentage"], color="#4C72B0")
    ax.axhline(analysis.REQUIRED_PERCENTAGE, color="red", linestyle="--",
               label=f"Required level ({analysis.REQUIRED_PERCENTAGE}%)")
    ax.set_title("Student Percentages")
    ax.set_xlabel("Student")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    return fig


def chart_subjects(df):
    averages = analysis.subject_averages(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(averages.index, averages.values, color="#55A868")
    ax.bar_label(bars, fmt="%.1f")
    ax.set_title("Subject Averages")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Average mark")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    return fig


def chart_categories(df):
    counts = analysis.category_counts(df)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(name) for name in counts.index], counts.values, color="#C44E52")
    ax.bar_label(bars)
    ax.set_title("Performance Categories")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of students")
    fig.tight_layout()
    return fig


def show_chart(fig):
    st.pyplot(fig)
    plt.close(fig)


try:
    raw = read_input()
except Exception:
    st.error("Could not read that file. Please upload a valid CSV file.")
    st.stop()

if raw is None:
    st.info("Upload a CSV above, or tick the sample box, to begin.")
    st.stop()

if raw.empty:
    st.error("The CSV has no rows. Please upload a file with student data.")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
if missing:
    st.error(
        "Your CSV is missing these columns: " + ", ".join(missing)
        + ". Please fix the header row and upload again."
    )
    st.write("Columns found in your file: " + ", ".join(raw.columns))
    st.stop()

try:
    cleaned, fixes = analysis.clean_data(raw)
    results = analysis.add_student_scores(cleaned)
    results = analysis.add_classification(results)
except Exception as error:
    st.error(f"Something went wrong while analysing the file: {error}")
    st.stop()

# ---------- Show everything ----------
st.header("1. Data cleaning")
st.write(f"Problems found and fixed: {len(fixes)}")
for text in fixes:
    st.write("- " + text)

st.header("2. Student results")
columns = ["Name", "Roll_No", "Class", "Total", "Average", "Percentage", "Category"]
st.dataframe(results[columns].round(2), use_container_width=True)
st.metric("Overall class average", f"{analysis.class_average(results):.2f}%")

st.header("3. Subject analysis")
st.dataframe(analysis.subject_averages(results).round(2).rename("Average"))
st.dataframe(pd.DataFrame(analysis.subject_extremes(results)), use_container_width=True)

st.header("4. Insights")
left, right = st.columns(2)
with left:
    st.subheader("Top 5 students")
    for line in analysis.top_lines(results):
        st.write(line.strip())
    st.subheader("Weakest subject")
    weakest = analysis.weakest_subjects(results)
    st.write(f"{', '.join(weakest.index)} (class average {weakest.iloc[0]:.2f})")
with right:
    st.subheader(f"Below required level (under {analysis.REQUIRED_PERCENTAGE}%)")
    flagged = analysis.below_required_students(results)
    if flagged.empty:
        st.write("None.")
    else:
        for _, row in flagged.iterrows():
            st.write(f"{row['Name']} (Roll {row['Roll_No']}): {row['Percentage']:.2f}%")
    st.subheader(f"Subjects under {analysis.SUBJECT_PASS_MARK}")
    weak_rows = analysis.weak_subject_marks(results)
    if not weak_rows:
        st.write("None.")
    else:
        for item in weak_rows:
            st.write(f"{item['Name']} (Roll {item['Roll_No']}): {', '.join(item['Weak'])}")

st.subheader("Observations")
for number, text in enumerate(analysis.make_observations(results), start=1):
    st.write(f"{number}. {text}")

st.header("5. Charts")
show_chart(chart_percentages(results))
col1, col2 = st.columns(2)
with col1:
    show_chart(chart_subjects(results))
with col2:
    show_chart(chart_categories(results))

st.header("6. Downloads")
st.download_button("Download cleaned_results.csv",
                   results.to_csv(index=False), "cleaned_results.csv", "text/csv")
st.download_button("Download analysis_report.txt",
                   analysis.build_report(results, fixes), "analysis_report.txt", "text/plain")