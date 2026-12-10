"""Command-line spam predictor: type a message, get SPAM or NOT SPAM."""
from pathlib import Path

import joblib

from utils import clean_text

# Build the path from this file's location, so it runs from any folder
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "spam_model.joblib"


def load_model(path=MODEL_PATH):
    """Load the saved pipeline (vectorizer + model)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at: {path}\n"
            "Run 'python train.py' first to create it."
        )
    return joblib.load(path)


def predict_message(model, message):
    """Return (is_spam, spam_probability_in_percent), or None if nothing to check."""
    cleaned = clean_text(message)
    if cleaned == "":
        return None  # no letters or numbers left after cleaning
    # predict_proba gives [ham_probability, spam_probability]
    spam_probability = model.predict_proba([cleaned])[0][1]
    return spam_probability >= 0.5, spam_probability * 100


def show_result(message, result):
    """Print one prediction in a clear, readable way."""
    is_spam, percent = result
    label = "SPAM" if is_spam else "NOT SPAM"
    print()
    print("Message          :", message)
    print("Prediction       :", label)
    print("Spam probability : {:.1f}%".format(percent))
    print("-" * 50)


def main():
    try:
        model = load_model()
    except FileNotFoundError as error:
        print(error)
        return

    print("Spam Detector (type 'quit' to exit)")
    print("=" * 50)

    while True:
        try:
            message = input("\nEnter a message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if message.lower() == "quit":
            print("Goodbye!")
            break
        if message == "":
            print("Please type a message first, or type 'quit' to exit.")
            continue

        result = predict_message(model, message)
        if result is None:
            print("That message has no letters or numbers to check. Try another one.")
            continue
        show_result(message, result)


if __name__ == "__main__":
    main()