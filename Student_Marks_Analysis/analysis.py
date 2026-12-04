"""
Student Marks Analysis - analysis.py
NOTE: students.csv contains SAMPLE / SIMULATED data (made up for practice).

Part 1: load the data and clean it.
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# ---------- Settings ----------
# Paths are built from this script's own location, so the program
# works no matter which folder you run it from.
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "students.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

SUBJECTS = ["Math", "English", "Science", "Computer", "Urdu"]
INFO_COLUMNS = ["Name", "Roll_No", "Class"]


# ---------- Step A: load ----------
def load_data(path):
    """Read the CSV and check it has the columns we need."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find the file: {path}")

    try:
        # comment="#" makes pandas skip the SAMPLE DATA note line
        df = pd.read_csv(path, comment="#")
    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file is empty.")

    # Remove accidental spaces around column names, e.g. " Math"
    df.columns = df.columns.str.strip()

    if df.empty:
        raise ValueError("The CSV has column names but no student rows.")

    required = INFO_COLUMNS + SUBJECTS
    missing_columns = [col for col in required if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing these columns: "
            + ", ".join(missing_columns)
            + ". Expected columns: "
            + ", ".join(required)
        )

    return df


# ---------- Step B: clean ----------
def clean_data(df):
    """
    1. Turn anything that is not a number into missing (NaN).
    2. Turn marks outside 0-100 into missing (NaN).
    3. Fill each missing mark with the MEDIAN of that subject.
    Returns the cleaned table and a list of text lines describing each fix.
    """
    cleaned = df.copy()
    fixes = []

    for subject in SUBJECTS:
        raw = cleaned[subject]

        # Text such as "abc" becomes NaN; real numbers stay numbers
        numbers = pd.to_numeric(raw, errors="coerce")

        # Marks below 0 or above 100 are invalid -> make them missing
        out_of_range = (numbers < 0) | (numbers > 100)
        numbers = numbers.mask(out_of_range)

        # Which rows need fixing now?
        needs_fix = numbers.isna()

        # Median of the valid marks only (NaN is ignored automatically)
        median = numbers.median()
        if pd.isna(median):
            raise ValueError(f"No valid marks at all in column '{subject}'.")

        # Record what we are about to change
        for idx in cleaned.index[needs_fix]:
            name = cleaned.loc[idx, "Name"]
            roll = cleaned.loc[idx, "Roll_No"]
            if pd.isna(raw[idx]):
                problem = "missing"
            elif out_of_range[idx]:
                problem = f"{raw[idx]} is outside 0-100"
            else:
                problem = f"'{raw[idx]}' is not a number"
            fixes.append(
                f"{name} (Roll {roll}), {subject}: {problem} "
                f"-> filled with median {median}"
            )

        cleaned[subject] = numbers.fillna(median)

    return cleaned, fixes


# ---------- Step C: totals, averages, percentages ----------
def add_student_scores(df):
    """Add Total, Average and Percentage columns for every student."""
    result = df.copy()
    max_total = len(SUBJECTS) * 100  # 5 subjects x 100 marks = 500

    result["Total"] = result[SUBJECTS].sum(axis=1)  # axis=1 = add across the row
    result["Average"] = result["Total"] / len(SUBJECTS)
    result["Percentage"] = result["Total"] / max_total * 100

    score_columns = ["Total", "Average", "Percentage"]
    result[score_columns] = result[score_columns].round(2)
    return result


# ---------- Step D: subject statistics ----------
def subject_averages(df):
    """Class average of each subject."""
    return df[SUBJECTS].mean().round(2)


def subject_extremes(df):
    """
    Highest and lowest mark in each subject, with the student name(s).
    If students tie, all of their names are listed.
    """
    rows = []
    for subject in SUBJECTS:
        highest = df[subject].max()
        lowest = df[subject].min()
        top_names = df.loc[df[subject] == highest, "Name"].tolist()
        low_names = df.loc[df[subject] == lowest, "Name"].tolist()
        rows.append(
            {
                "Subject": subject,
                "Highest": highest,
                "Highest_By": ", ".join(top_names),
                "Lowest": lowest,
                "Lowest_By": ", ".join(low_names),
            }
        )
    return rows


def class_average(df):
    """Overall class average = mean of every student's percentage."""
    return round(df["Percentage"].mean(), 2)


# ---------- Step E: classification ----------
CATEGORY_ORDER = ["Excellent", "Good", "Average", "Needs Improvement"]
REQUIRED_PERCENTAGE = 50  # below this = below the required level


def classify(percentage):
    """Return the category for one percentage (checked from highest down)."""
    if percentage >= 85:
        return "Excellent"
    if percentage >= 70:
        return "Good"
    if percentage >= 50:
        return "Average"
    return "Needs Improvement"


def add_classification(df):
    """Add a Category column and a Below_Required flag (True/False)."""
    result = df.copy()
    result["Category"] = result["Percentage"].apply(classify)
    result["Below_Required"] = result["Percentage"] < REQUIRED_PERCENTAGE
    return result


def category_counts(df):
    """How many students are in each category (0 if a category is empty)."""
    return df["Category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)


def below_required_students(df):
    """Students whose percentage is under the required level, lowest first."""
    flagged = df[df["Below_Required"]]
    return flagged.sort_values("Percentage")


# ---------- Step F: insights ----------
SUBJECT_PASS_MARK = 50  # a subject mark below this needs improvement


def top_students(df, n=5):
    """Top n students by percentage. keep='all' keeps students tied for the last place."""
    columns = ["Name", "Roll_No", "Class", "Percentage", "Category"]
    return df.nlargest(n, "Percentage", keep="all")[columns]


def weakest_subjects(df):
    """Subject(s) with the lowest class average. More than one if they tie."""
    averages = subject_averages(df)
    return averages[averages == averages.min()]


def weak_subject_marks(df):
    """For each student, list the subjects where the mark is below 50."""
    rows = []
    for _, row in df.iterrows():
        weak = [f"{s} ({row[s]:g})" for s in SUBJECTS if row[s] < SUBJECT_PASS_MARK]
        if weak:
            rows.append(
                {"Name": row["Name"], "Roll_No": row["Roll_No"], "Weak": weak}
            )
    return rows


def make_observations(df):
    """Build observations from the data. Every number comes from calculation."""
    observations = []
    total_students = len(df)

    # 1. Strongest vs weakest subject
    averages = subject_averages(df)
    best = averages.idxmax()
    worst = averages.idxmin()
    gap = round(averages.max() - averages.min(), 2)
    observations.append(
        f"{best} is the strongest subject ({averages[best]:.2f}) and "
        f"{worst} is the weakest ({averages[worst]:.2f}), a gap of {gap:.2f} marks."
    )

    # 2. Compare classes (only if there are at least 2 different classes)
    by_class = df.groupby("Class")["Percentage"].mean().round(2)
    if len(by_class) >= 2 and by_class.max() > by_class.min():
        high_class = by_class.idxmax()
        low_class = by_class.idxmin()
        diff = round(by_class.max() - by_class.min(), 2)
        observations.append(
            f"Class {high_class} has the highest average percentage "
            f"({by_class[high_class]:.2f}%) and Class {low_class} the lowest "
            f"({by_class[low_class]:.2f}%), a difference of {diff:.2f} points."
        )

    # 3. Share of students rated Good or Excellent
    strong = int(df["Category"].isin(["Excellent", "Good"]).sum())
    observations.append(
        f"{strong} of {total_students} students "
        f"({strong / total_students * 100:.1f}%) are rated Good or Excellent."
    )

    # 4. Weak subjects hidden behind a passing overall percentage
    has_weak_subject = (df[SUBJECTS] < SUBJECT_PASS_MARK).any(axis=1)
    hidden = has_weak_subject & ~df["Below_Required"]
    observations.append(
        f"{int(has_weak_subject.sum())} students "
        f"({has_weak_subject.sum() / total_students * 100:.1f}%) scored below "
        f"{SUBJECT_PASS_MARK} in at least one subject, and {int(hidden.sum())} "
        f"of them still have an overall percentage of {REQUIRED_PERCENTAGE}% or "
        f"more, so a passing total can hide a weak subject."
    )

    return observations


# ---------- Step G: charts ----------
# False = just save the PNG files. Set to True if you also want each chart
# to pop up in a window (close the window to continue the script).
SHOW_CHARTS = False

CATEGORY_COLORS = {
    "Excellent": "#2e7d32",          # green
    "Good": "#1976d2",               # blue
    "Average": "#f9a825",            # amber
    "Needs Improvement": "#d32f2f",  # red
}


def save_chart(fig, filename):
    """tight_layout -> savefig -> (optional) show -> close. Returns the file path."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # create outputs/ if missing
    fig.tight_layout()                             # stops labels being cut off
    path = OUTPUT_DIR / filename
    fig.savefig(path, dpi=150)                     # save BEFORE show
    if SHOW_CHARTS:
        plt.show()
    plt.close(fig)                                 # free memory after each chart
    return path


def chart_student_percentages(df):
    """Bar chart: each student's percentage, best to worst, colored by category."""
    ordered = df.sort_values("Percentage", ascending=False)
    colors = [CATEGORY_COLORS[c] for c in ordered["Category"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(ordered["Name"], ordered["Percentage"], color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    line = ax.axhline(
        REQUIRED_PERCENTAGE, color="red", linestyle="--", linewidth=1,
        label=f"Required level ({REQUIRED_PERCENTAGE}%)",
    )

    ax.set_title("Student Percentages (SAMPLE data)", fontsize=14)
    ax.set_xlabel("Student")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    handles = [Patch(color=CATEGORY_COLORS[c], label=c) for c in CATEGORY_ORDER]
    ax.legend(handles=handles + [line], loc="upper right")
    return save_chart(fig, "student_percentages.png")


def chart_subject_averages(df):
    """Bar chart: class average of each subject."""
    averages = subject_averages(df)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(averages.index, averages.values, color="#1976d2")
    ax.bar_label(bars, fmt="%.2f", padding=2)

    ax.set_title("Subject-wise Class Average (SAMPLE data)", fontsize=14)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Average mark (out of 100)")
    ax.set_ylim(0, 100)
    return save_chart(fig, "subject_averages.png")


def chart_category_counts(df):
    """Count-bar chart: how many students are in each performance category."""
    counts = category_counts(df)
    colors = [CATEGORY_COLORS[c] for c in counts.index]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(counts.index, counts.values, color=colors)
    ax.bar_label(bars, fmt="%d", padding=2)

    ax.set_title("Performance Categories (SAMPLE data)", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of students")
    ax.set_ylim(0, counts.max() + 1)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # whole numbers only
    return save_chart(fig, "performance_categories.png")


def create_charts(df):
    """Draw all 3 charts and return the list of saved file paths."""
    return [
        chart_student_percentages(df),
        chart_subject_averages(df),
        chart_category_counts(df),
    ]


# ---------- Step H: report and cleaned CSV ----------
REPORT_FILE = OUTPUT_DIR / "analysis_report.txt"
CLEANED_FILE = OUTPUT_DIR / "cleaned_results.csv"


def top_lines(df):
    """Top 5 as ready-to-print text lines (ties share the same rank)."""
    top = top_students(df)
    ranks = top["Percentage"].rank(method="min", ascending=False).astype(int)
    lines = []
    for idx, row in top.iterrows():
        lines.append(
            f"  {ranks[idx]}. {row['Name']} (Roll {row['Roll_No']}, {row['Class']}): "
            f"{row['Percentage']:.2f}% - {row['Category']}"
        )
    return lines


def build_report(df, fixes):
    """Put every finding into one block of text."""
    bar = "=" * 64
    lines = [
        bar,
        "STUDENT MARKS ANALYSIS REPORT",
        "NOTE: This is SAMPLE / SIMULATED data (made up for practice).",
        bar,
        "",
        "1. DATA CLEANING",
        f"Problems found and fixed: {len(fixes)}",
    ]
    lines += [f"  - {text}" for text in fixes]

    lines += ["", "2. STUDENT PERFORMANCE"]
    columns = ["Name", "Roll_No", "Class", "Total", "Average", "Percentage", "Category"]
    table = df[columns].to_string(index=False, float_format="{:.2f}".format)
    lines += table.split("\n")
    lines.append(f"Overall class average: {class_average(df):.2f}%")

    lines += ["", "Performance categories:"]
    for category, count in category_counts(df).items():
        lines.append(f"  {category:<18} {count}")

    lines += ["", f"Below required level (under {REQUIRED_PERCENTAGE}%):"]
    flagged = below_required_students(df)
    if flagged.empty:
        lines.append("  None.")
    else:
        for _, row in flagged.iterrows():
            lines.append(f"  {row['Name']} (Roll {row['Roll_No']}): {row['Percentage']:.2f}%")

    lines += ["", "3. SUBJECT AVERAGES"]
    for subject, value in subject_averages(df).items():
        lines.append(f"  {subject:<10} {value:.2f}")
    lines += ["", "Highest and lowest mark per subject:"]
    for row in subject_extremes(df):
        lines.append(
            f"  {row['Subject']:<10} "
            f"Highest: {row['Highest']:g} ({row['Highest_By']})  |  "
            f"Lowest: {row['Lowest']:g} ({row['Lowest_By']})"
        )

    lines += ["", "4. TOP PERFORMERS"]
    lines += top_lines(df)

    lines += ["", "5. IMPROVEMENT AREAS"]
    weakest = weakest_subjects(df)
    lines.append(f"Weakest subject: {', '.join(weakest.index)} (class average {weakest.iloc[0]:.2f})")
    lines.append(f"Students with any subject under {SUBJECT_PASS_MARK}:")
    weak_rows = weak_subject_marks(df)
    if not weak_rows:
        lines.append("  None.")
    else:
        for item in weak_rows:
            lines.append(f"  {item['Name']} (Roll {item['Roll_No']}): {', '.join(item['Weak'])}")

    lines += ["", "6. OBSERVATIONS"]
    for number, text in enumerate(make_observations(df), start=1):
        lines.append(f"  {number}. {text}")

    lines += ["", bar]
    return "\n".join(lines) + "\n"


def save_outputs(df, fixes):
    """Write analysis_report.txt and cleaned_results.csv. Returns both paths."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # create outputs/ if missing
    REPORT_FILE.write_text(build_report(df, fixes), encoding="utf-8")
    df.to_csv(CLEANED_FILE, index=False)           # index=False = no extra row-number column
    return [REPORT_FILE, CLEANED_FILE]


# ---------- Run ----------
def main():
    try:
        df = load_data(DATA_FILE)
    except (FileNotFoundError, ValueError) as error:
        print("Problem with the data file:", error)
        sys.exit(1)

    print(f"Loaded {len(df)} students from {DATA_FILE.name}")

    try:
        cleaned, fixes = clean_data(df)
    except ValueError as error:
        print("Problem while cleaning:", error)
        sys.exit(1)

    print("\n--- Data cleaning report ---")
    print(f"Problems found: {len(fixes)}")
    for line in fixes:
        print("  -", line)

    # Part 2: analysis
    results = add_student_scores(cleaned)
    # Part 3: classification
    results = add_classification(results)

    print("\n--- Student results ---")
    columns = ["Name", "Roll_No", "Class", "Total", "Average", "Percentage", "Category"]
    print(results[columns].to_string(index=False, float_format="{:.2f}".format))

    print("\n--- Subject averages ---")
    for subject, value in subject_averages(results).items():
        print(f"  {subject:<10} {value:.2f}")

    print("\n--- Highest and lowest mark per subject ---")
    for row in subject_extremes(results):
        print(
            f"  {row['Subject']:<10} "
            f"Highest: {row['Highest']:g} ({row['Highest_By']})  |  "
            f"Lowest: {row['Lowest']:g} ({row['Lowest_By']})"
        )

    print(f"\nOverall class average: {class_average(results):.2f}%")

    print("\n--- Performance categories ---")
    for category, count in category_counts(results).items():
        print(f"  {category:<18} {count}")

    print(f"\n--- Below required level (under {REQUIRED_PERCENTAGE}%) ---")
    flagged = below_required_students(results)
    if flagged.empty:
        print("  None. Every student is at or above the required level.")
    else:
        for _, row in flagged.iterrows():
            print(f"  {row['Name']} (Roll {row['Roll_No']}): {row['Percentage']:.2f}%")

    # Part 4: insights
    print("\n--- Top 5 students ---")
    for text in top_lines(results):
        print(text)

    print("\n--- Weakest subject ---")
    weakest = weakest_subjects(results)
    print(f"  {', '.join(weakest.index)} (class average {weakest.iloc[0]:.2f})")

    print(f"\n--- Students needing improvement (any subject under {SUBJECT_PASS_MARK}) ---")
    weak_rows = weak_subject_marks(results)
    if not weak_rows:
        print("  None. Every mark is 50 or above.")
    else:
        for item in weak_rows:
            print(f"  {item['Name']} (Roll {item['Roll_No']}): {', '.join(item['Weak'])}")

    print("\n--- Observations ---")
    for number, text in enumerate(make_observations(results), start=1):
        print(f"  {number}. {text}")

    # Part 5: charts
    print("\n--- Charts ---")
    for path in create_charts(results):
        print(f"  Saved: {path.relative_to(BASE_DIR)}")

    # Part 6: report and cleaned data
    print("\n--- Report files ---")
    for path in save_outputs(results, fixes):
        print(f"  Saved: {path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()