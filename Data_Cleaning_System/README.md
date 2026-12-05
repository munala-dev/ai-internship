# Data Cleaning and Preprocessing System

A Python program that loads a messy CSV file, detects data quality problems, cleans and preprocesses the data, prints a cleaning report, and exports a cleaned CSV.

> **SAMPLE / SIMULATED DATA:** `raw_data.csv` is made-up practice data. All names, emails, salaries and other values are fictional and were created on purpose to contain problems.

## Libraries

- Python 3
- pandas
- NumPy
- Matplotlib (bonus chart)

## Problems planted in the dataset

`raw_data.csv` has 40 rows and 8 columns: `Customer_ID, Name, Age, Gender, City, Email, Join_Date, Salary`.

| Problem | Example |
|---|---|
| Empty cells | Blank Age, Gender, City and Email values |
| Fake-missing text | `N/A`, `unknown`, `?` and cells containing only spaces |
| Exact duplicate rows | 5 rows repeated word for word |
| Hidden duplicates | `Ali Khan` vs `  ali khan `, `Ayesha Malik` vs `AYESHA MALIK` |
| Extra spaces | `  Usman Tariq `, `Bilal  Hussain`, `  Faisalabad  ` |
| Inconsistent Gender | `M`, `male`, `Male`, `F`, `female`, `Female` |
| Inconsistent City | `lahore`, `LAHORE`, `Lahore` |
| Mixed date formats | `2024-01-15`, `15/01/2024`, `Jan 15 2024` |
| Numbers stored as text | Salary as `"50,000"` or `Rs 65000` |
| Impossible ages | `-5` and `250` |
| Row with missing Name | Customer `C032` has `N/A` as its Name |

## How to install and run

1. Install Python 3 and open a terminal in the `Data_Cleaning_System` folder.
2. Install the libraries:

```
python -m pip install -r requirements.txt
```

3. Run the program:

```
python cleaning.py
```

The script builds its file paths from its own location, so it runs from any folder. It creates the `outputs` folder if it is missing.

## What the program does

1. **Load:** reads `raw_data.csv` with every cell as plain text, so nothing is changed silently. Shows the first 5 rows, row and column counts, column names and data types.
2. **Detect issues (on a copy):** counts missing values per column (including fake-missing text and blank cells), exact and hidden duplicates, cells with extra spaces, and inconsistent formats in Gender, City, Email, Join_Date, Salary and Age.
3. **Clean text, numbers and dates:**
   - strips and collapses extra spaces
   - converts fake-missing text and blank cells to real missing values
   - converts Age and Salary to numbers (removes `Rs` and commas)
   - treats impossible ages (below 0 or above 120) as missing
   - parses Join_Date into one format (`yyyy-mm-dd`) and reports how many dates failed
   - standardizes Gender to Male/Female, City and Name to Title Case, Email to lowercase
4. **Handle missing values and duplicates:**
   - drops a row only if Customer_ID or Name is missing
   - removes duplicates after text is standardized, so hidden duplicates are caught
   - fills Age and Salary with the median
   - fills City with the most common value
   - fills Gender and Email with `Unknown`
5. **Preprocess:**
   - checks Gender contains only Male, Female or Unknown
   - converts Age to whole numbers
   - adds `Salary_Scaled` (min-max scaling from 0 to 1, safe against division by zero)
   - sets Gender and City to the category type
6. **Report and export:** prints and saves the cleaning report, saves the cleaned CSV, and proves `raw_data.csv` was not changed (file fingerprint and row count).
7. **Bonus chart:** a bar chart of missing values per column, before vs after cleaning.

## Outputs

- `outputs/cleaned_data.csv`: the final dataset (32 rows, 9 columns)
- `outputs/cleaning_report.txt`: the cleaning report
- `outputs/missing_values_comparison.png`: the bonus chart

`raw_data.csv` is never modified. The program only reads it.

## Example report output

```
SUMMARY
  Original rows:                     40
  Original columns:                  8
  Missing values detected (before):  10
  Exact duplicate rows found:        5
  Hidden duplicates (case/spaces):   2
  Rows dropped (no ID or Name):      1
  Duplicate rows removed:            7
  Records remaining:                 32
  Columns in final data:             9
  Missing values remaining:          0
  Row check: 40 - 1 - 7 = 32
```

The full report, including the data type changes and the numbered list of every fix, is saved in `outputs/cleaning_report.txt`. A screenshot is in `screenshots/cleaning_report.png`.

## Notes and assumptions

- Dates written with slashes (`15/01/2024`) are read as day/month/year.
- Missing Gender and Email values are set to `Unknown` instead of guessing.
- Impossible ages are not counted in the "missing before" total, because they were real numbers. They become missing during cleaning and are then filled with the median.

## Folder structure

```
Data_Cleaning_System/
|-- raw_data.csv
|-- cleaning.py
|-- requirements.txt
|-- README.md
|-- outputs/
|   |-- cleaned_data.csv
|   |-- cleaning_report.txt
|   |-- missing_values_comparison.png
|-- screenshots/
    |-- cleaning_report.png
```