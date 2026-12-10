"""Helper functions: load the dataset and clean text."""
import csv
import re
from pathlib import Path

import pandas as pd

# Build paths from this file's location, so the project runs from any folder
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"


def read_file(path, encoding):
    """Read the file with one encoding and return a DataFrame (label, message)."""
    # Look at the first line to detect which format we have
    with open(path, encoding=encoding) as f:
        first_line = f.readline()

    if first_line.lstrip("\ufeff").startswith("v1"):
        # Kaggle format: comma-separated, header v1/v2, empty extra columns
        df = pd.read_csv(path, encoding=encoding, usecols=[0, 1],
                         header=0, names=["label", "message"])
    else:
        # UCI format: tab-separated, no header
        df = pd.read_csv(path, sep="\t", header=None, names=["label", "message"],
                         encoding=encoding, quoting=csv.QUOTE_NONE)
    return df


def load_dataset(path=DATA_PATH):
    """Load the dataset (UCI or Kaggle) as two columns: label (0/1) and message."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Download the SMS Spam Collection and save it as data/spam.csv"
        )

    # Try utf-8 first, fall back to latin-1 if the file has odd characters
    df = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = read_file(path, encoding)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("Could not read the dataset file.")

    # Keep only the two needed columns and map labels: ham = 0, spam = 1
    df = df[["label", "message"]].copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label", "message"])
    df["label"] = df["label"].astype(int)
    df["message"] = df["message"].astype(str)
    return df.reset_index(drop=True)


def clean_text(text):
    """Light cleaning: lowercase, remove odd characters, remove extra spaces."""
    text = str(text).lower()
    # Keep letters, numbers and spaces. Numbers stay on purpose (spam signal).
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Turn many spaces into one, and trim both ends
    text = re.sub(r"\s+", " ", text).strip()
    return text


def show_summary(df):
    """Print a simple summary of the dataset."""
    names = df["label"].map({0: "ham", 1: "spam"})
    print("Shape (rows, columns):", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nLabel counts:")
    print(names.value_counts())
    print("\nLabel percentages:")
    print((names.value_counts(normalize=True) * 100).round(1))
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nDuplicate messages:", df["message"].duplicated().sum())
    print("\nAverage message length (characters) per class:")
    print(df["message"].str.len().groupby(names).mean().round(1))
    print("\nNote: the data is imbalanced (about 87% ham, 13% spam).")


if __name__ == "__main__":
    # This part runs only when you type: python utils.py
    samples = [
        "Congratulations!!! You have WON a FREE prize.   Call 0800 now!",
        "Are we still meeting at 5 pm tomorrow?",
        "  TXT WIN to 80062 &  get $100 !!!  ",
    ]
    print("Testing clean_text on 3 messages:")
    for s in samples:
        print("  before:", repr(s))
        print("  after :", repr(clean_text(s)))
        print()

    print("Dataset summary")
    print("---------------")
    show_summary(load_dataset())