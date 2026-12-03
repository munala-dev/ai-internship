# utils.py - text preprocessing functions
import re  # regular expressions: used to clean text
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download the NLTK data if it is missing (quiet=True hides the messages)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Words we KEEP even though NLTK calls them stopwords.
# The Mixed class depends on these contrast and negation words.
KEEP_WORDS = {
    "but", "not", "no", "nor", "however", "although", "though",
    "yet", "while", "despite", "never"
}

# NLTK stopwords MINUS the words we keep
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS

lemmatizer = WordNetLemmatizer()


def expand_contractions(text):
    """Turn contractions into plain words: don't -> do not."""
    text = text.replace("’", "'")           # curly apostrophe -> normal one
    text = text.replace("won't", "will not")
    text = text.replace("can't", "can not")
    text = text.replace("cannot", "can not")
    text = text.replace("n't", " not")      # didn't -> did not, isn't -> is not
    return text


def preprocess_text(text):
    """Clean one sentence and return it as a single cleaned string."""
    # 1. Lowercase
    text = text.lower()

    # 2. Expand contractions BEFORE removing punctuation
    text = expand_contractions(text)

    # 3. Replace anything that is not a letter or space with a space
    #    (this removes punctuation and numbers without gluing words together)
    text = re.sub(r"[^a-z\s]", " ", text)

    # 4. Tokenization
    tokens = word_tokenize(text)

    # 5. Stopword removal (KEEP_WORDS are protected)
    tokens = [word for word in tokens if word not in STOP_WORDS]

    # 6. Lemmatization: first as a noun, then as a verb
    #    (so "loved" -> "love" and "batteries" -> "battery")
    tokens = [lemmatizer.lemmatize(lemmatizer.lemmatize(w), pos="v") for w in tokens]

    return " ".join(tokens)


# This block only runs when you run utils.py directly (python utils.py)
if __name__ == "__main__":
    tests = [
        "I like the features but the app is very slow!",
        "I don't like it, it isn't worth the money.",
        "Great camera,but the battery’s terrible.",
    ]
    for t in tests:
        print(t, "->", preprocess_text(t))