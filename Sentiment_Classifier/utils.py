# utils.py - text preprocessing functions
import string  # gives us a list of punctuation characters
from nltk.corpus import stopwords  # list of common words
from nltk.tokenize import word_tokenize  # splits text into words
from nltk.stem import WordNetLemmatizer  # turns words into base form

# Words we want to KEEP even though NLTK calls them stopwords.
# The Mixed class depends on these contrast and negation words.
KEEP_WORDS = {
    "but", "not", "no", "nor", "however", "although", "though",
    "yet", "while", "despite", "never", "cannot", "can't", "don't",
    "didn't", "doesn't", "isn't", "wasn't", "won't", "couldn't",
    "wouldn't", "shouldn't", "hasn't", "haven't", "hadn't", "aren't",
    "weren't"
}

# Build our stopword list: NLTK's English stopwords MINUS the words we keep
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS

# Create the lemmatizer once so we can reuse it
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    """Clean one sentence and return it as a single cleaned string."""

    # 1. Lowercase: "Love" and "love" become the same word
    text = text.lower()

    # 2. Remove apostrophes first so "can't" becomes "cant" (we handle this below)
    #    Instead of deleting them, we keep contractions by only removing
    #    other punctuation. Apostrophes are removed at the end of this step.
    punctuation_to_remove = string.punctuation.replace("'", "")
    text = text.translate(str.maketrans("", "", punctuation_to_remove))

    # 3. Tokenization: split the sentence into a list of words
    tokens = word_tokenize(text)

    # 4. Stopword removal (but keep words in KEEP_WORDS)
    tokens = [word for word in tokens if word not in STOP_WORDS]

    # 5. Lemmatization: reduce each word to its base form
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # 6. Remove leftover apostrophes and empty pieces like "'s"
    tokens = [word.replace("'", "") for word in tokens]
    tokens = [word for word in tokens if word != ""]

    # Join the words back into one string, separated by spaces
    return " ".join(tokens)