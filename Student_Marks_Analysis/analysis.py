"""
Student Marks Analysis - analysis.py
NOTE: students.csv contains SAMPLE / SIMULATED data (made up for practice).

Part 1: load the data and clean it.
"""

import sys
from pathlib import Path

import pandas as pd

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


if __name__ == "__main__":
    main()