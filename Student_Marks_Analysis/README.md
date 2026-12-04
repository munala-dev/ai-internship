# Student Marks Analysis Program

A Python program that analyzes student marks and produces insights, charts and a report. It also includes a Streamlit dashboard where you can upload your own marks CSV.

> **NOTE: SAMPLE / SIMULATED DATA.** The file `students.csv` contains made-up students and marks created for practice. It is not real student data. It also includes 2 deliberately bad records (one missing mark, one mark above 100) so the cleaning step has something to fix.

## What it does

1. Loads `students.csv` (12 students, 5 subjects).
2. Cleans the data (missing values and marks outside 0-100).
3. Calculates total, average and percentage per student.
4. Calculates subject averages, highest and lowest mark per subject, and the class average.
5. Classifies each student and flags those below the required level.
6. Finds the top 5 students, the weakest subject, and students weak in specific subjects.
7. Creates 3 charts and saves them as PNG files.
8. Saves a text report and a cleaned CSV.

## Libraries used

Python, NumPy, Pandas, Matplotlib, and Streamlit (for the bonus dashboard).

## How to install

Open a terminal inside the `Student_Marks_Analysis` folder and run:

```
pip install -r requirements.txt
```

## How to run

**The analysis script:**

```
python analysis.py
```

This prints the results and saves all files into the `outputs/` folder.

**The Streamlit dashboard (bonus):**

```
python -m streamlit run app.py
```

(If `streamlit run app.py` works on your computer, that also works.)

Your browser opens at `http://localhost:8501`. Upload a marks CSV, or tick the sample box to use `students.csv`.

Your CSV must have these columns: `Name, Roll_No, Class, Math, English, Science, Computer, Urdu`. If any are missing, the app shows a friendly error message.

## Classification criteria

| Category | Percentage |
|----------|-----------|
| Excellent | 85 or more |
| Good | 70 to 84.99 |
| Average | 50 to 69.99 |
| Needs Improvement | below 50 |

- Students with a percentage **below 50** are flagged as below the required level.
- Any student with a mark **below 50 in a subject** is listed as needing improvement in that subject.

## Analysis process

1. **Load:** read the CSV with Pandas, using column names (not positions).
2. **Clean:** marks below 0 or above 100 are treated as invalid and converted to missing. Every missing mark is then filled with the **median** of that subject, and each fix is printed.
3. **Calculate:** Total = sum of the 5 subjects. Average = Total / 5. Percentage = Total / 500 x 100.
4. **Classify:** apply the percentage rules in the table above.
5. **Find insights:** top 5 (ties share a rank), weakest subject (ties are all shown), weak subject marks, and observations computed from the data.
6. **Visualize and save:** 3 charts, `analysis_report.txt` and `cleaned_results.csv`.

## Key findings (from the sample data)

- Overall class average: **68.55%**
- Top student: **<<name>>** with **<<percentage>>%**
- Weakest subject: **<<subject>>** (class average **<<value>>**)
- Strongest subject: **<<subject>>** (class average **<<value>>**)
- Students below the required level (under 50%): **<<names, or "none">>**
- Cleaning fixed 2 problems: one missing mark (filled with the subject median) and one mark above 100 (converted to missing, then filled with the median).

See `outputs/analysis_report.txt` for the full list of findings and observations.

## Folder structure

```
Student_Marks_Analysis/
├── students.csv          sample (simulated) input data
├── analysis.py           main analysis program
├── app.py                Streamlit dashboard (bonus)
├── requirements.txt      libraries to install
├── README.md             this file
├── outputs/
│   ├── student_percentages.png
│   ├── subject_averages.png
│   ├── performance_categories.png
│   ├── analysis_report.txt
│   └── cleaned_results.csv
└── screenshots/          screenshots of the program running
```