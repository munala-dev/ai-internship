# model.py - load data, preprocess, train, evaluate and save the sentiment model
import os
import pandas as pd
import joblib  # saves and loads Python objects
import matplotlib.pyplot as plt  # for drawing and saving pictures
import seaborn as sns  # makes the chart look nicer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from utils import preprocess_text  # our cleaning function from utils.py

# Folder of this file, so paths work no matter where you run the script from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- 1. LOAD AND CLEAN ----------
df = pd.read_csv(os.path.join(BASE_DIR, "dataset.csv"))
print("Loaded", len(df), "sentences")

# Clean every sentence and store it in a new column
df["clean_text"] = df["text"].apply(preprocess_text)

# X = the input (cleaned text), y = the answer (the label)
X = df["clean_text"]
y = df["sentiment"]

# ---------- 2. SPLIT ----------
# 80% for training, 20% for testing
# random_state=42 makes the split the same every time you run it
# stratify=y keeps the same class balance in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training sentences:", len(X_train))
print("Testing sentences :", len(X_test))

# ---------- 3. TF-IDF ----------
# TF-IDF turns text into numbers. We use single words only: with just
# 100 sentences, word pairs (bigrams) made the model score lower.
vectorizer = TfidfVectorizer()

# fit_transform on training data: learn the vocabulary AND convert
X_train_tfidf = vectorizer.fit_transform(X_train)
# transform on test data: convert using the vocabulary learned from training
X_test_tfidf = vectorizer.transform(X_test)

print("Number of features (words):", X_train_tfidf.shape[1])

# ---------- 4. TRAIN ----------
# max_iter=1000 gives it enough steps to finish learning
# C=10 makes the model trust the training data more (more confident answers)
model = LogisticRegression(max_iter=1000, C=10)
model.fit(X_train_tfidf, y_train)
print("Model trained successfully!")

# ---------- 5. EVALUATION ----------
# Predict the labels of the 20 test sentences
y_pred = model.predict(X_test_tfidf)

# Accuracy: share of correct predictions
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy, 3))

# Classification report: precision, recall, F1 for each class
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ---------- 6. BONUS: CONFUSION MATRIX ----------
# The class names in the order the model uses them (alphabetical)
labels = model.classes_

# Count how often each true class was predicted as each class
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Draw the grid as a colored heatmap with the numbers written inside
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title("Confusion Matrix")
plt.tight_layout()

# Save the picture (close it afterwards so the program keeps going)
plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"))
plt.close()
print("\nSaved confusion_matrix.png")

# ---------- 7. BONUS: SAVE THE MODEL ----------
joblib.dump(model, os.path.join(BASE_DIR, "model.pkl"))
# Save the vectorizer too: new sentences must be converted
# with the exact same vocabulary the model was trained on
joblib.dump(vectorizer, os.path.join(BASE_DIR, "vectorizer.pkl"))
print("Saved model.pkl and vectorizer.pkl")

# ---------- 8. CROSS-VALIDATION ----------
# With only 20 test sentences one split can be lucky or unlucky.
# Cross-validation trains and tests 5 times on 5 different slices of the
# data. A pipeline chains the vectorizer and the model so each round
# learns its vocabulary from its own training part only.
pipe = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000, C=10))
scores = cross_val_score(pipe, X, y, cv=5)
print("\n5-fold cross-validation accuracy:",
      round(scores.mean(), 3), "+/-", round(scores.std(), 3))

# ---------- 9. PREDICTION ----------
print("\n--- Sentiment Prediction ---")
user_sentence = input("Enter your sentence: ").strip()

if user_sentence == "":
    print("Please type a sentence.")
else:
    # Clean it with the SAME function used for training
    clean_sentence = preprocess_text(user_sentence)

    if clean_sentence == "":
        print("No useful words found. Try a longer sentence.")
    else:
        # Convert with the SAME vectorizer (transform only, never fit again)
        sentence_tfidf = vectorizer.transform([clean_sentence])

        # Predict. The result is a list, so we take the first item [0]
        prediction = model.predict(sentence_tfidf)[0]
        print("Predicted Sentiment:", prediction)

        # BONUS: how confident the model is in each class
        probabilities = model.predict_proba(sentence_tfidf)[0]
        print("\nConfidence for each class:")
        for class_name, prob in zip(model.classes_, probabilities):
            print(f"  {class_name}: {prob * 100:.1f}%")