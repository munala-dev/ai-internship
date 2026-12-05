"""
Data Cleaning and Preprocessing System
NOTE: raw_data.csv contains SAMPLE / SIMULATED data. All names, emails
and salaries are made up for practice.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Settings (defined once, used everywhere)
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "raw_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Text that really means "missing". Compared in lowercase, after stripping
# spaces. The empty string "" also covers cells that contain only spaces.
FAKE_MISSING_TOKENS = ["n/a", "na", "unknown", "?", "", "null", "none", "nan", "-"]

# Ages outside this range are treated as impossible.
MIN_AGE = 0
MAX_AGE = 120


# ---------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------
def clean_spaces(series):
    """Strip leading/trailing spaces and collapse double spaces."""
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def missing_mask(series):
    """True where a cell is empty, only spaces, or fake-missing text."""
    return clean_spaces(series).str.lower().isin(FAKE_MISSING_TOKENS)


def missing_table(df):
    """Count missing values per column (blank cells and fake text)."""
    rows = []
    for col in df.columns:
        stripped = df[col].astype(str).str.strip()
        blank = int((stripped == "").sum())
        total = int(missing_mask(df[col]).sum())
        rows.append(
            {
                "Column": col,
                "Blank_or_spaces": blank,
                "Fake_text": total - blank,
                "Total_missing": total,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Part 1: load and overview
# ---------------------------------------------------------------
def load_data():
    """Read raw_data.csv exactly as written (everything as text)."""
    df = pd.read_csv(
        RAW_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )
    return df


def show_overview(df):
    """Print first 5 rows, shape, column names and data types."""
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    print("=" * 60)
    print("STEP 1: LOAD DATA (SAMPLE / SIMULATED DATA)")
    print("=" * 60)
    print("pandas version:", pd.__version__)
    print("Reading file:", RAW_FILE)
    print()
    print("First 5 rows:")
    print(df.head())
    print()
    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])
    print()
    print("Column names:", list(df.columns))
    print()
    print("Data types:")
    print(df.dtypes)


# ---------------------------------------------------------------
# Part 2: detect issues (nothing is changed here)
# ---------------------------------------------------------------
def detect_issues(df_raw):
    """Print every data quality problem found. Works on a copy."""
    df = df_raw.copy()
    issues = {}

    print()
    print("=" * 60)
    print("STEP 2: DETECT ISSUES (before cleaning)")
    print("=" * 60)

    # --- 1. Missing values ---
    table = missing_table(df)
    total_missing = int(table["Total_missing"].sum())
    print()
    print("1) Missing values per column (blank cells + fake-missing text):")
    print(table.to_string(index=False))
    print("Total missing values detected:", total_missing)

    # --- 2. Duplicates ---
    exact_dups = int(df.duplicated().sum())
    normalized = df.apply(lambda col: clean_spaces(col).str.lower())
    dup_mask = normalized.duplicated()
    all_dups = int(dup_mask.sum())
    print()
    print("2) Duplicate rows:")
    print("   Exact duplicates (identical text):", exact_dups)
    print("   Hidden duplicates (differ only by case/spaces):", all_dups - exact_dups)
    print("   Total duplicates after ignoring case/spaces:", all_dups)
    print("   Duplicate rows found (CSV line number = line in VS Code):")
    dup_view = df.loc[dup_mask, ["Customer_ID", "Name"]].copy()
    dup_view.insert(0, "CSV_line", dup_view.index + 2)
    print(dup_view.to_string(index=False))

    # --- 3. Extra spaces ---
    print()
    print("3) Cells with extra spaces (leading, trailing or double):")
    any_space_issue = False
    for col in df.columns:
        as_text = df[col].astype(str)
        count = int((as_text != clean_spaces(as_text)).sum())
        if count > 0:
            any_space_issue = True
            print("   " + col + ":", count, "cell(s)")
    if not any_space_issue:
        print("   None found")

    # --- 4. Inconsistent formats ---
    print()
    print("4) Inconsistent formats:")

    gender = clean_spaces(df["Gender"])
    gender_values = sorted(set(gender[~missing_mask(df["Gender"])]))
    print("   Gender values found:", gender_values)

    city = clean_spaces(df["City"])
    city_ok = city[~missing_mask(df["City"])]
    print("   City: distinct spellings:", city_ok.nunique(),
          "| distinct if case is ignored:", city_ok.str.lower().nunique())

    email = clean_spaces(df["Email"])
    email_ok = email[~missing_mask(df["Email"])]
    print("   Email: not all lowercase:", int((email_ok != email_ok.str.lower()).sum()))

    dates = clean_spaces(df["Join_Date"])
    dates_ok = dates[~missing_mask(df["Join_Date"])]
    n_iso = int(dates_ok.str.fullmatch(r"\d{4}-\d{2}-\d{2}").sum())
    n_slash = int(dates_ok.str.fullmatch(r"\d{2}/\d{2}/\d{4}").sum())
    n_text = int(dates_ok.str.fullmatch(r"[A-Za-z]{3} \d{2} \d{4}").sum())
    n_other = len(dates_ok) - n_iso - n_slash - n_text
    print("   Join_Date formats: yyyy-mm-dd:", n_iso,
          "| dd/mm/yyyy:", n_slash,
          "| Mon dd yyyy:", n_text,
          "| other:", n_other)

    salary = clean_spaces(df["Salary"])
    salary_ok = salary[~missing_mask(df["Salary"])]
    s_plain = int(salary_ok.str.fullmatch(r"\d+").sum())
    s_comma = int(salary_ok.str.fullmatch(r"\d{1,3}(,\d{3})+").sum())
    s_rs = int(salary_ok.str.contains(r"^rs", case=False, regex=True).sum())
    s_other = len(salary_ok) - s_plain - s_comma - s_rs
    print("   Salary formats: plain digits:", s_plain,
          "| with commas:", s_comma,
          "| with Rs prefix:", s_rs,
          "| other:", s_other)

    age = clean_spaces(df["Age"])
    age_ok = age[~missing_mask(df["Age"])]
    age_num = pd.to_numeric(age_ok, errors="coerce")
    not_number = int(age_num.isna().sum())
    impossible = int(((age_num < MIN_AGE) | (age_num > MAX_AGE)).sum())
    print("   Age: not a number:", not_number,
          "| impossible (outside", MIN_AGE, "to", str(MAX_AGE) + "):", impossible)

    issues["missing_by_col_before"] = table
    issues["missing_total_before"] = total_missing
    issues["exact_duplicates"] = exact_dups
    return issues


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df_raw = load_data()
    show_overview(df_raw)
    issues = detect_issues(df_raw)


if __name__ == "__main__":
    main()