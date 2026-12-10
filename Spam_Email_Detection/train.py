"""Train the spam model, evaluate it, and save it."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from utils import clean_text, load_dataset

# Build paths from this file's location, so it runs from any folder
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODEL_DIR / "spam_model.joblib"
MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.png"
REPORT_PATH = OUTPUT_DIR / "evaluation_report.txt"


def prepare_data():
    """Load the data, clean the text, and remove duplicate messages."""
    df = load_dataset()
    print("Rows loaded:", len(df))

    # Clean the text BEFORE the pipeline (kept outside the pipeline on purpose)
    df["clean"] = df["message"].apply(clean_text)

    # Remove messages that became empty after cleaning
    df = df[df["clean"] != ""]

    # Remove duplicates BEFORE splitting, so no message is in both train and test
    before = len(df)
    df = df.drop_duplicates(subset="clean").reset_index(drop=True)
    print("Duplicate messages removed:", before - len(df))
    print("Rows after removing duplicates:", len(df))
    return df


def split_data(df):
    """Stratified 80/20 split. The test set is not used for training."""
    X = df["clean"]
    y = df["label"]
    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def build_pipeline():
    """TF-IDF turns text into numbers, Naive Bayes learns spam vs ham."""
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("model", MultinomialNB(alpha=0.1)),
    ])


def evaluate(pipeline, X_test, y_test):
    """Predict on the test set and return the metrics."""
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["ham", "spam"], digits=3
    )
    matrix = confusion_matrix(y_test, y_pred)
    return accuracy, report, matrix


def save_confusion_matrix(matrix, path):
    """Draw the confusion matrix with matplotlib and save it as a PNG."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")

    names = ["ham", "spam"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (test set)")

    # Write the count inside each square
    limit = matrix.max() / 2
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > limit else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color=color, fontsize=16)

    plt.tight_layout()
    plt.savefig(path, dpi=150)  # save BEFORE show
    plt.show()                  # close the window to continue
    plt.close()


def save_report(path, info, accuracy, baseline, report, matrix):
    """Save the evaluation results to a text file."""
    tn, fp, fn, tp = matrix.ravel()
    lines = [
        "Spam Detection - Evaluation Report",
        "==================================",
        f"scikit-learn version: {sklearn.__version__}",
        f"Rows after cleaning and removing duplicates: {info['total']}",
        f"Training messages: {info['train']}",
        f"Test messages: {info['test']}",
        "",
        f"Accuracy: {accuracy:.4f}",
        f"Baseline accuracy (always say ham): {baseline:.4f}",
        "",
        "Classification report:",
        report,
        "Confusion matrix (rows = true, columns = predicted):",
        "              pred ham   pred spam",
        f"true ham      {tn:8d}   {fp:9d}",
        f"true spam     {fn:8d}   {tp:9d}",
        "",
        f"Spam caught: {tp} of {tp + fn}",
        f"Spam missed: {fn}",
        f"Ham wrongly flagged as spam: {fp}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    # Create the output folders if they are missing
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = prepare_data()
    X_train, X_test, y_train, y_test = split_data(df)
    print("\nTraining messages:", len(X_train), "| spam:", int(y_train.sum()))
    print("Test messages    :", len(X_test), "| spam:", int(y_test.sum()))
    print("Spam share in train: {:.1f}%".format(y_train.mean() * 100))
    print("Spam share in test : {:.1f}%".format(y_test.mean() * 100))

    # fit() learns the vocabulary and the model from the TRAINING data only
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    print("\nTraining finished. Words in vocabulary:", vocab_size)

    # Evaluate on the test set the model has never seen
    accuracy, report, matrix = evaluate(pipeline, X_test, y_test)
    baseline = 1 - y_test.mean()  # accuracy if we always said "ham"

    print("\nAccuracy: {:.4f}".format(accuracy))
    print("Baseline accuracy (always say ham): {:.4f}".format(baseline))
    print("\nClassification report:")
    print(report)
    print("Confusion matrix (rows = true, columns = predicted):")
    print(matrix)

    # Save the whole pipeline (vectorizer + model) in one file
    joblib.dump(pipeline, MODEL_PATH)
    print("\nModel saved to:", MODEL_PATH)

    info = {"total": len(df), "train": len(X_train), "test": len(X_test)}
    save_report(REPORT_PATH, info, accuracy, baseline, report, matrix)
    print("Report saved to:", REPORT_PATH)

    # Draw the picture last, because plt.show() waits until you close it
    save_confusion_matrix(matrix, MATRIX_PATH)
    print("Confusion matrix image saved to:", MATRIX_PATH)


if __name__ == "__main__":
    main()