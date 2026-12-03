# model.py - load data, preprocess, train the sentiment model
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from utils import preprocess_text  # our cleaning function from utils.py

# 1. Load the dataset
df = pd.read_csv("dataset.csv")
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