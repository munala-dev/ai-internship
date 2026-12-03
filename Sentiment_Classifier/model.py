# model.py - load data, preprocess, train the sentiment model
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from utils import preprocess_text  # our cleaning function from utils.py

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load the dataset
df = pd.read_csv(os.path.join(BASE_DIR, "dataset.csv"))
print("Loaded", len(df), "sentences")

# 2. Clean every sentence and store it in a new column
df["clean_text"] = df["text"].apply(preprocess_text)

# 3. X = the input (cleaned text), y = the answer (the label)
X = df["clean_text"]
y = df["sentiment"]

# 4. Split: 80% for training, 20% for testing
#    random_state=42 makes the split the same every time you run it
#    stratify=y keeps the same class balance in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training sentences:", len(X_train))
print("Testing sentences :", len(X_test))

# 5. TF-IDF: turn text into numbers
#    ngram_range=(1, 2) also looks at pairs of words like "but app",
#    which helps the model spot Mixed sentences
vectorizer = TfidfVectorizer(ngram_range=(1, 2))

# fit_transform on training data: learn the vocabulary AND convert
X_train_tfidf = vectorizer.fit_transform(X_train)
# transform on test data: convert using the vocabulary learned from training
X_test_tfidf = vectorizer.transform(X_test)

print("Number of features (words/pairs):", X_train_tfidf.shape[1])

# 6. Train the Logistic Regression model
#    max_iter=1000 gives it enough steps to finish learning
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("Model trained successfully!")


# ---------- EVALUATION ----------
from sklearn.metrics import accuracy_score, classification_report

# 7. Ask the model to predict the labels of the 20 test sentences
y_pred = model.predict(X_test_tfidf)

# 8. Accuracy: share of correct predictions
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy, 3))

# 9. Classification report: precision, recall, F1 for each class
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# ---------- PREDICTION ----------

# ---------- BONUS 1: CONFUSION MATRIX ----------
import matplotlib.pyplot as plt  # for drawing and saving pictures
import seaborn as sns  # makes the chart look nicer
from sklearn.metrics import confusion_matrix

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

# Save the picture as a file (close it afterwards so the program keeps going)
plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"))
plt.close()
print("\nSaved confusion_matrix.png")

# ---------- BONUS 2: SAVE THE MODEL ----------
import joblib  # saves and loads Python objects

# Save the trained model to model.pkl
joblib.dump(model, os.path.join(BASE_DIR, "model.pkl"))

# Save the vectorizer too, because new sentences must be converted
# with the exact same vocabulary the model was trained on
joblib.dump(vectorizer, os.path.join(BASE_DIR, "vectorizer.pkl"))

print("Saved model.pkl and vectorizer.pkl")



print("\n--- Sentiment Prediction ---")

# 10. Ask the user to type a sentence
user_sentence = input("Enter your sentence: ")

# 11. Clean it with the SAME function used for training
clean_sentence = preprocess_text(user_sentence)

# 12. Convert to numbers with the SAME vectorizer (transform only, never fit again)
sentence_tfidf = vectorizer.transform([clean_sentence])

# 13. Predict. The result is a list, so we take the first item [0]
prediction = model.predict(sentence_tfidf)[0]

print("Predicted Sentiment:", prediction)



# BONUS 3: show how confident the model is in each class
# predict_proba gives one probability per class, in the order of model.classes_
probabilities = model.predict_proba(sentence_tfidf)[0]

print("\nConfidence for each class:")
for class_name, prob in zip(model.classes_, probabilities):
    print(f"  {class_name}: {prob * 100:.1f}%")