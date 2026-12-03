# Quick test of our preprocessing function
from utils import preprocess_text

samples = [
    "I like the features but the app is very slow!",
    "The food was NOT good, however the service was great.",
    "Although the room was noisy, the view was spectacular.",
]

for sentence in samples:
    print("Original :", sentence)
    print("Cleaned  :", preprocess_text(sentence))
    print()