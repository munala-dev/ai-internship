"""
Data Cleaning and Preprocessing System
NOTE: raw_data.csv contains SAMPLE / SIMULATED data. All names, emails
and salaries are made up for practice.
"""

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Settings (defined once, used everywhere)
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
RAW_FILE = BASE_DIR / "raw_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CLEAN_FILE = OUTPUT_DIR / "cleaned_data.csv"
REPORT_FILE = OUTPUT_DIR / "cleaning_report.txt"
CHART_FILE = OUTPUT_DIR / "missing_values_comparison.png"

# Text that really means "missing". Compared in lowercase, after stripping
# spaces. The empty string "" also covers cells that contain only spaces.
FAKE_MISSING_TOKENS = ["n/a", "na", "unknown", "?", "", "null", "none", "nan", "-"]

# Ages outside this range are treated as impossible.
MIN_AGE = 0
MAX_AGE = 120

# Date formats found in Join_Date. Each one is tried in turn.
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%b %d %Y"]

# Gender spellings and what they become.
GENDER_MAP = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}

# How to fill missing values after duplicates are removed.
NUMERIC_FILL_COLUMNS = ["Age", "Salary"]       # filled with the median
MODE_FILL_COLUMNS = ["City"]                   # filled with the most common value
UNKNOWN_FILL_COLUMNS = ["Gender", "Email"]     # filled with "Unknown"
KEY_COLUMNS = ["Customer_ID", "Name"]          # row is dropped if either is missing

# Preprocessing settings
ALLOWED_GENDERS = ["Male", "Female", "Unknown"]
CATEGORY_COLUMNS = ["Gender", "City"]
SCALE_COLUMN = "Salary"
SCALED_COLUMN = "Salary_Scaled"


# ---------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------
def clean_spaces(series):
    """Strip leading/trailing spaces and collapse double spaces."""
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def missing_mask(series):
    """True where a cell is empty, only spaces, or fake-missing text."""
    return clean_spaces(series).str.lower().isin(FAKE_MISSING_TOKENS)


def count_changed(before, after):
    """Count cells that differ between two columns (missing == missing)."""
    both_missing = before.isna() & after.isna()
    return int(((before != after) & ~both_missing).sum())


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


def parse_dates(series):
    """Try each known date format; anything that fits none becomes NaT."""
    parsed = pd.to_datetime(series, format=DATE_FORMATS[0], errors="coerce")
    for fmt in DATE_FORMATS[1:]:
        attempt = pd.to_datetime(series, format=fmt, errors="coerce")
        parsed = parsed.fillna(attempt)
    return parsed


def min_max_scale(series):
    """Scale numbers to the range 0 to 1. Safe when all values are equal."""
    low = series.min()
    high = series.max()
    if pd.isna(low) or high == low:
        return pd.Series(0.0, index=series.index)
    return (series - low) / (high - low)


def file_fingerprint(path):
    """Return the SHA-256 hash of a file (changes if the file changes)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    issues["hidden_duplicates"] = all_dups - exact_dups
    return issues


# ---------------------------------------------------------------
# Part 3: clean text, fake-missing values, numbers, dates
# ---------------------------------------------------------------
def clean_basic(df_raw):
    """Return a cleaned copy plus a list of fixes. df_raw is not changed."""
    df = df_raw.copy()
    fixes = []

    # 1) Strip and collapse extra spaces in every column
    changed_cells = 0
    for col in df.columns:
        cleaned = clean_spaces(df[col])
        changed_cells += count_changed(df[col], cleaned)
        df[col] = cleaned
    fixes.append("Removed extra spaces (leading, trailing, double) in "
                 + str(changed_cells) + " cell(s)")

    # 2) Fake-missing text and blank cells become real missing values
    converted = 0
    for col in df.columns:
        mask = missing_mask(df[col])
        converted += int(mask.sum())
        df[col] = df[col].mask(mask)
    fixes.append("Converted " + str(converted)
                 + " blank / fake-missing cell(s) to real missing values")

    # 3) Age: text to number, impossible ages become missing
    age_num = pd.to_numeric(df["Age"], errors="coerce")
    impossible_mask = (age_num < MIN_AGE) | (age_num > MAX_AGE)
    impossible = int(impossible_mask.sum())
    df["Age"] = age_num.mask(impossible_mask)
    fixes.append("Converted Age to numbers; set " + str(impossible)
                 + " impossible age(s) to missing")

    # 4) Salary: remove "Rs" and commas, then convert to numbers
    salary_text = df["Salary"].str.replace(r"rs\.?", "", case=False, regex=True)
    salary_text = salary_text.str.replace(",", "", regex=False)
    salary_text = salary_text.str.replace(" ", "", regex=False)
    salary_before_missing = int(df["Salary"].isna().sum())
    df["Salary"] = pd.to_numeric(salary_text, errors="coerce")
    salary_failed = int(df["Salary"].isna().sum()) - salary_before_missing
    fixes.append("Removed 'Rs' and commas from Salary and converted to numbers ("
                 + str(salary_failed) + " value(s) could not be converted)")

    # 5) Join_Date: parse the three formats into one date type
    date_before_missing = int(df["Join_Date"].isna().sum())
    df["Join_Date"] = parse_dates(df["Join_Date"])
    date_failed = int(df["Join_Date"].isna().sum()) - date_before_missing
    fixes.append("Parsed Join_Date into one date format ("
                 + str(date_failed) + " date(s) could not be parsed)")

    # 6) Standardize text (needed so hidden duplicates match later)
    before = df["Gender"].copy()
    df["Gender"] = df["Gender"].str.lower().map(GENDER_MAP)
    unmapped = int(df["Gender"].isna().sum()) - int(before.isna().sum())
    fixes.append("Standardized Gender to Male/Female ("
                 + str(count_changed(before, df["Gender"]))
                 + " cell(s) changed, " + str(unmapped) + " unrecognised)")

    before = df["City"].copy()
    df["City"] = df["City"].str.title()
    fixes.append("Standardized City to Title Case ("
                 + str(count_changed(before, df["City"])) + " cell(s) changed)")

    before = df["Email"].copy()
    df["Email"] = df["Email"].str.lower()
    fixes.append("Standardized Email to lowercase ("
                 + str(count_changed(before, df["Email"])) + " cell(s) changed)")

    before = df["Name"].copy()
    df["Name"] = df["Name"].str.title()
    fixes.append("Standardized Name to Title Case ("
                 + str(count_changed(before, df["Name"])) + " cell(s) changed)")

    return df, fixes


def show_clean_summary(df, fixes):
    """Print what clean_basic did."""
    print()
    print("=" * 60)
    print("STEP 3: CLEAN TEXT, FAKE-MISSING VALUES, NUMBERS, DATES")
    print("=" * 60)
    print()
    print("Fixes applied:")
    for fix in fixes:
        print(" -", fix)
    print()
    print("Missing values per column now (real missing values):")
    print(df.isna().sum().to_string())
    print("Total missing now:", int(df.isna().sum().sum()))
    print()
    print("Data types now:")
    print(df.dtypes)
    print()
    print("First 5 rows now:")
    print(df.head())
    print()
    print("Rows:", df.shape[0], "| Columns:", df.shape[1],
          "(rows are not removed yet)")


# ---------------------------------------------------------------
# Part 4: handle missing values and remove duplicates
# ---------------------------------------------------------------
def handle_missing_and_duplicates(df_in):
    """Drop unusable rows, remove duplicates, fill remaining gaps."""
    df = df_in.copy()
    fixes = []
    stats = {}
    stats["rows_before"] = len(df)

    # 1) Drop rows where Customer_ID or Name is missing
    key_missing = df[KEY_COLUMNS].isna().any(axis=1)
    dropped_key = int(key_missing.sum())
    df = df.loc[~key_missing].copy()
    stats["dropped_missing_key"] = dropped_key
    fixes.append("Dropped " + str(dropped_key)
                 + " row(s) with missing Customer_ID or Name")

    # 2) Remove duplicates (text is already standardized, so hidden ones match)
    dup_mask = df.duplicated(keep="first")
    dups_removed = int(dup_mask.sum())
    dup_view = df.loc[dup_mask, ["Customer_ID", "Name"]].copy()
    dup_view.insert(0, "CSV_line", dup_view.index + 2)
    stats["duplicates_removed"] = dups_removed
    stats["duplicate_rows"] = dup_view
    df = df.drop_duplicates(keep="first").copy()
    df = df.reset_index(drop=True)
    fixes.append("Removed " + str(dups_removed)
                 + " duplicate row(s) after standardizing text")

    # 3) Fill numeric columns with the median
    fill_values = {}
    for col in NUMERIC_FILL_COLUMNS:
        n_missing = int(df[col].isna().sum())
        median_value = df[col].median()
        if n_missing > 0 and not pd.isna(median_value):
            df[col] = df[col].fillna(median_value)
            fill_values[col] = median_value
            fixes.append("Filled " + str(n_missing) + " missing " + col
                         + " value(s) with the median (" + str(median_value) + ")")

    # 4) Fill categorical columns with the most common value
    for col in MODE_FILL_COLUMNS:
        n_missing = int(df[col].isna().sum())
        modes = df[col].mode(dropna=True)
        mode_value = modes.iloc[0] if len(modes) > 0 else "Unknown"
        if n_missing > 0:
            df[col] = df[col].fillna(mode_value)
            fill_values[col] = mode_value
            fixes.append("Filled " + str(n_missing) + " missing " + col
                         + " value(s) with the most common value (" + str(mode_value) + ")")

    # 5) Fill other categorical columns with "Unknown"
    for col in UNKNOWN_FILL_COLUMNS:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            df[col] = df[col].fillna("Unknown")
            fill_values[col] = "Unknown"
            fixes.append("Filled " + str(n_missing) + " missing " + col
                         + " value(s) with 'Unknown'")

    stats["fill_values"] = fill_values
    stats["rows_after"] = len(df)
    return df, fixes, stats


def show_missing_dup_summary(df, fixes, stats):
    """Print what handle_missing_and_duplicates did."""
    print()
    print("=" * 60)
    print("STEP 4: HANDLE MISSING VALUES AND DUPLICATES")
    print("=" * 60)
    print()
    print("Fixes applied:")
    for fix in fixes:
        print(" -", fix)
    print()
    print("Duplicate rows removed (CSV_line = line in raw_data.csv):")
    print(stats["duplicate_rows"].to_string(index=False))
    print()
    print("Rows before:", stats["rows_before"], "| Rows after:", stats["rows_after"])
    print("Missing values per column now:")
    print(df.isna().sum().to_string())
    print("Total missing now:", int(df.isna().sum().sum()))
    print("Duplicate rows left:", int(df.duplicated().sum()))
    print("Customer_ID all unique:", df["Customer_ID"].is_unique)


# ---------------------------------------------------------------
# Part 5: preprocessing (categories, scaling, final data types)
# ---------------------------------------------------------------
def preprocess(df_in):
    """Make categories consistent, scale Salary, set final data types."""
    df = df_in.copy()
    fixes = []
    stats = {}

    # 1) Gender must be Male, Female or Unknown
    bad_gender = ~df["Gender"].isin(ALLOWED_GENDERS)
    n_bad = int(bad_gender.sum())
    df["Gender"] = df["Gender"].mask(bad_gender, "Unknown")
    fixes.append("Checked Gender values are only Male/Female/Unknown ("
                 + str(n_bad) + " value(s) corrected)")

    # 2) Age to whole numbers (no missing values are left at this point)
    df["Age"] = df["Age"].round().astype(int)
    fixes.append("Converted Age to whole numbers (integer type)")

    # 3) Round Salary to 2 decimals
    df[SCALE_COLUMN] = df[SCALE_COLUMN].round(2)

    # 4) Min-max scaling of Salary into a NEW column
    scaled = min_max_scale(df[SCALE_COLUMN]).round(4)
    position = df.columns.get_loc(SCALE_COLUMN) + 1
    df.insert(position, SCALED_COLUMN, scaled)
    stats["salary_min"] = df[SCALE_COLUMN].min()
    stats["salary_max"] = df[SCALE_COLUMN].max()
    fixes.append("Added " + SCALED_COLUMN + " using min-max scaling (0 to 1) from "
                 + SCALE_COLUMN + " (min " + str(stats["salary_min"])
                 + ", max " + str(stats["salary_max"]) + ")")

    # 5) Category type for label columns
    for col in CATEGORY_COLUMNS:
        df[col] = df[col].astype("category")
    fixes.append("Converted " + " and ".join(CATEGORY_COLUMNS)
                 + " to category type")

    return df, fixes, stats


def show_preprocess_summary(df, fixes, stats):
    """Print what preprocess did."""
    print()
    print("=" * 60)
    print("STEP 5: PREPROCESSING")
    print("=" * 60)
    print()
    print("Fixes applied:")
    for fix in fixes:
        print(" -", fix)
    print()
    print("Gender counts:")
    print(df["Gender"].value_counts().to_string())
    print()
    print("City counts:")
    print(df["City"].value_counts().to_string())
    print()
    print("Salary min:", stats["salary_min"], "| Salary max:", stats["salary_max"])
    print("Salary_Scaled min:", df[SCALED_COLUMN].min(),
          "| Salary_Scaled max:", df[SCALED_COLUMN].max())
    print()
    print("Final data types:")
    print(df.dtypes)
    print()
    print("First 5 rows of the final dataset:")
    print(df.head())
    print()
    print("Final shape: rows =", df.shape[0], "| columns =", df.shape[1])
    print("Missing values left:", int(df.isna().sum().sum()))


# ---------------------------------------------------------------
# Part 6: export, safety check and cleaning report
# ---------------------------------------------------------------
def export_clean_data(df):
    """Save the final dataset to outputs/cleaned_data.csv."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False, encoding="utf-8", date_format="%Y-%m-%d")


def dtype_changes(df_before, df_after):
    """List columns whose data type is different after cleaning."""
    changes = []
    for col in df_before.columns:
        if col in df_after.columns:
            type_before = str(df_before[col].dtype)
            type_after = str(df_after[col].dtype)
            if type_before != type_after:
                changes.append((col, type_before, type_after))
    return changes


def build_report(df_raw, df_final, issues, stats, all_fixes, raw_unchanged):
    """Build the cleaning report as a list of text lines."""
    n_raw = len(df_raw)
    dropped = stats["dropped_missing_key"]
    removed = stats["duplicates_removed"]
    lines = []

    lines.append("=" * 60)
    lines.append("DATA CLEANING REPORT")
    lines.append("(SAMPLE / SIMULATED DATA - all values are made up)")
    lines.append("=" * 60)
    lines.append("")
    lines.append("SUMMARY")
    lines.append(f"  Original rows:                     {n_raw}")
    lines.append(f"  Original columns:                  {df_raw.shape[1]}")
    lines.append(f"  Missing values detected (before):  {issues['missing_total_before']}")
    lines.append(f"  Exact duplicate rows found:        {issues['exact_duplicates']}")
    lines.append(f"  Hidden duplicates (case/spaces):   {issues['hidden_duplicates']}")
    lines.append(f"  Rows dropped (no ID or Name):      {dropped}")
    lines.append(f"  Duplicate rows removed:            {removed}")
    lines.append(f"  Records remaining:                 {len(df_final)}")
    lines.append(f"  Columns in final data:             {df_final.shape[1]}")
    lines.append(f"  Missing values remaining:          {int(df_final.isna().sum().sum())}")
    lines.append(f"  Row check: {n_raw} - {dropped} - {removed} = {n_raw - dropped - removed}")
    lines.append("")
    lines.append("COLUMNS WHOSE DATA TYPE CHANGED (before -> after)")
    for col, type_before, type_after in dtype_changes(df_raw, df_final):
        lines.append(f"  {col}: {type_before} -> {type_after}")
    lines.append(f"  New column added: {SCALED_COLUMN} ({df_final[SCALED_COLUMN].dtype})")
    lines.append("")
    lines.append(f"FIXES APPLIED ({len(all_fixes)})")
    for number, fix in enumerate(all_fixes, start=1):
        lines.append(f"  {number}. {fix}")
    lines.append("")
    lines.append("FILES")
    lines.append("  Cleaned data: outputs/cleaned_data.csv")
    lines.append("  This report:  outputs/cleaning_report.txt")
    lines.append("  Chart:        outputs/missing_values_comparison.png")
    if raw_unchanged:
        lines.append("  raw_data.csv: unchanged (same fingerprint and row count)")
    else:
        lines.append("  raw_data.csv: WARNING - the file changed, please investigate")
    lines.append("=" * 60)
    return lines


def save_and_print_report(lines):
    """Print the report and save it to outputs/cleaning_report.txt."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print()
    print("=" * 60)
    print("STEP 6: CLEANING REPORT")
    print("=" * 60)
    for line in lines:
        print(line)


# ---------------------------------------------------------------
# Part 7 (bonus): chart of missing values before vs after
# ---------------------------------------------------------------
def save_missing_chart(issues, df_final):
    """Draw a bar chart (before vs after) and save it as a PNG file."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    table = issues["missing_by_col_before"]
    columns = list(table["Column"])
    before = [int(v) for v in table["Total_missing"]]
    after = [int(df_final[col].isna().sum()) for col in columns]

    positions = np.arange(len(columns))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(positions - width / 2, before, width,
           label="Before cleaning", color="#d9534f")
    ax.bar(positions + width / 2, after, width,
           label="After cleaning", color="#5cb85c")

    # Write the number above each bar
    for x, value in zip(positions - width / 2, before):
        ax.text(x, value + 0.05, str(value), ha="center", va="bottom")
    for x, value in zip(positions + width / 2, after):
        ax.text(x, value + 0.05, str(value), ha="center", va="bottom")

    top = max(before + after + [1])
    ax.set_ylim(0, top + 1)
    ax.set_yticks(range(0, top + 2))
    ax.set_xticks(positions)
    ax.set_xticklabels(columns, rotation=30, ha="right")
    ax.set_xlabel("Column")
    ax.set_ylabel("Number of missing values")
    ax.set_title("Missing values per column: before vs after cleaning\n"
                 "(SAMPLE / SIMULATED DATA)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_FILE, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Fingerprint of the raw file BEFORE anything runs
    raw_hash_before = file_fingerprint(RAW_FILE)

    df_raw = load_data()
    show_overview(df_raw)
    issues = detect_issues(df_raw)
    df_clean, fixes1 = clean_basic(df_raw)
    show_clean_summary(df_clean, fixes1)
    df_filled, fixes2, stats2 = handle_missing_and_duplicates(df_clean)
    show_missing_dup_summary(df_filled, fixes2, stats2)
    df_final, fixes3, stats3 = preprocess(df_filled)
    show_preprocess_summary(df_final, fixes3, stats3)

    # Export, chart, then prove the raw file was not touched
    export_clean_data(df_final)
    save_missing_chart(issues, df_final)
    raw_hash_after = file_fingerprint(RAW_FILE)
    raw_rows_after = len(load_data())
    raw_unchanged = (raw_hash_before == raw_hash_after) and (raw_rows_after == len(df_raw))

    # Report
    all_fixes = fixes1 + fixes2 + fixes3
    report_lines = build_report(df_raw, df_final, issues, stats2, all_fixes, raw_unchanged)
    save_and_print_report(report_lines)

    # Confirmations
    saved_rows = len(pd.read_csv(CLEAN_FILE, encoding="utf-8"))
    print()
    print("Cleaned data saved to:", CLEAN_FILE)
    print("Rows in saved file:", saved_rows)
    print("Report saved to:", REPORT_FILE)
    print("Chart saved to:", CHART_FILE)
    print("raw_data.csv unchanged:", raw_unchanged, "| rows in raw file:", raw_rows_after)


if __name__ == "__main__":
    main()