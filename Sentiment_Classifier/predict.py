# predict.py - load the saved model and predict one sentence
import os
import joblib
from utils import preprocess_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the files that model.py saved
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

user_sentence = input("Enter your sentence: ").strip()

if user_sentence == "":
    print("Please type a sentence.")
else:
    clean_sentence = preprocess_text(user_sentence)

    if clean_sentence == "":
        print("No useful words found. Try a longer sentence.")
    else:
        sentence_tfidf = vectorizer.transform([clean_sentence])
        prediction = model.predict(sentence_tfidf)[0]
        print("Predicted Sentiment:", prediction)

        print("\nConfidence for each class:")
        probabilities = model.predict_proba(sentence_tfidf)[0]
        for class_name, prob in zip(model.classes_, probabilities):
            print(f"  {class_name}: {prob * 100:.1f}%")