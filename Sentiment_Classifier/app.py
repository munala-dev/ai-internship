# app.py - a simple menu for the sentiment classifier
import pandas as pd
import joblib
from utils import preprocess_text

# Load the saved model and vectorizer once, at the start
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


def predict_one():
    """Ask for one sentence and show the prediction."""
    sentence = input("Enter your sentence: ")
    features = vectorizer.transform([preprocess_text(sentence)])
    prediction = model.predict(features)[0]
    print("Predicted Sentiment:", prediction)

    # Show confidence for each class
    probabilities = model.predict_proba(features)[0]
    for class_name, prob in zip(model.classes_, probabilities):
        print(f"  {class_name}: {prob * 100:.1f}%")


def predict_file():
    """Ask for a CSV file name and predict every sentence in it."""
    filename = input("Enter CSV file name (press Enter for new_sentences.csv): ")
    if filename.strip() == "":
        filename = "new_sentences.csv"

    # Try to read the file; show a friendly message if it doesn't exist
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print("File not found:", filename)
        return

    features = vectorizer.transform(df["text"].apply(preprocess_text))
    df["predicted_sentiment"] = model.predict(features)

    print()
    for index, row in df.iterrows():
        print(f"{row['predicted_sentiment']:<10} | {row['text']}")


# The menu loop: keeps running until the user chooses 3
while True:
    print("\n=== Sentiment Classifier ===")
    print("1. Predict one sentence")
    print("2. Predict sentences from a CSV file")
    print("3. Quit")
    choice = input("Choose an option (1-3): ")

    if choice == "1":
        predict_one()
    elif choice == "2":
        predict_file()
    elif choice == "3":
        print("Goodbye!")
        break
    else:
        print("Invalid choice, please type 1, 2 or 3.")