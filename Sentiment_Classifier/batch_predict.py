# batch_predict.py - predict many sentences at once using the saved model
import os
import pandas as pd
import joblib
from utils import preprocess_text

# Folder of this file, so paths work no matter where you run the script from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Load the saved model and vectorizer (no retraining needed)
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

# 2. Read the sentences from the CSV file
df = pd.read_csv(os.path.join(BASE_DIR, "new_sentences.csv"))

# 3. Clean every sentence with the same function used in training
clean_text = df["text"].apply(preprocess_text)

# 4. Convert to numbers and predict all of them at once
features = vectorizer.transform(clean_text)
df["predicted_sentiment"] = model.predict(features)

# 5. Print each sentence with its prediction
print("Batch predictions:\n")
for index, row in df.iterrows():
    print(f"{row['predicted_sentiment']:<10} | {row['text']}")