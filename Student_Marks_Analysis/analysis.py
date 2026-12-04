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

    marks = cleaned[SUBJECTS]
    print(
        f"\nCheck after cleaning: {int(marks.isna().sum().sum())} missing marks, "
        f"lowest mark {marks.min().min()}, highest mark {marks.max().max()}"
    )


if __name__ == "__main__":
    main()