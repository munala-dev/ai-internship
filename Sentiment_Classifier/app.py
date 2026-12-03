# app.py - a simple menu for the sentiment classifier
import os
import pandas as pd
import joblib
from utils import preprocess_text

# Folder of this file, so paths work no matter where you run the script from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the saved model and vectorizer once, at the start
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))


def predict_one():
    """Ask for one sentence and show the prediction."""
    sentence = input("Enter your sentence: ").strip()
    if sentence == "":
        print("Please type a sentence.")
        return

    clean_sentence = preprocess_text(sentence)
    if clean_sentence == "":
        print("No useful words found. Try a longer sentence.")
        return

    features = vectorizer.transform([clean_sentence])
    prediction = model.predict(features)[0]
    print("Predicted Sentiment:", prediction)

    # Show confidence for each class
    probabilities = model.predict_proba(features)[0]
    for class_name, prob in zip(model.classes_, probabilities):
        print(f"  {class_name}: {prob * 100:.1f}%")


def load_csv():
    """Ask for a CSV file name and return it as a table (or None if it fails)."""
    filename = input("Enter CSV file name (press Enter for new_sentences.csv): ").strip()
    if filename == "":
        filename = "new_sentences.csv"

    # A plain file name is looked up next to this script
    if not os.path.isabs(filename):
        filename = os.path.join(BASE_DIR, filename)

    # Try to read the file; show a friendly message if it doesn't work
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print("File not found:", filename)
        return None

    # The file must have a column called "text"
    if "text" not in df.columns:
        print('The CSV needs a column named "text".')
        return None

    # Ignore empty rows
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    return df


def add_predictions(df):
    """Add predicted_sentiment and confidence_percent columns to the table."""
    features = vectorizer.transform(df["text"].apply(preprocess_text))
    df["predicted_sentiment"] = model.predict(features)

    # Confidence = the highest probability for each sentence, as a percentage
    probabilities = model.predict_proba(features)
    df["confidence_percent"] = (probabilities.max(axis=1) * 100).round(1)
    return df


def predict_file():
    """Predict every sentence in a CSV file and print the results."""
    df = load_csv()
    if df is None:
        return

    df = add_predictions(df)
    print()
    for index, row in df.iterrows():
        print(f"{row['predicted_sentiment']:<10} | {row['text']}")


def export_results():
    """Predict every sentence in a CSV file and save the results to a new CSV."""
    df = load_csv()
    if df is None:
        return

    df = add_predictions(df)

    # Save the results (index=False means: don't write the row numbers)
    df.to_csv(os.path.join(BASE_DIR, "results.csv"), index=False)
    print("Saved", len(df), "predictions to results.csv")


# The menu loop: keeps running until the user chooses 4
while True:
    print("\n=== Sentiment Classifier ===")
    print("1. Predict one sentence")
    print("2. Predict sentences from a CSV file")
    print("3. Export predictions to results.csv")
    print("4. Quit")
    choice = input("Choose an option (1-4): ").strip()

    if choice == "1":
        predict_one()
    elif choice == "2":
        predict_file()
    elif choice == "3":
        export_results()
    elif choice == "4":
        print("Goodbye!")
        break
    else:
        print("Invalid choice, please type 1, 2, 3 or 4.")