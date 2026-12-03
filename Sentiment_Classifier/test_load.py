# Test that the saved model can be loaded and used without retraining
import joblib
from utils import preprocess_text

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

sentence = "The food was great and the staff were friendly"
features = vectorizer.transform([preprocess_text(sentence)])
print("Predicted Sentiment:", model.predict(features)[0])