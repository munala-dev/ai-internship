# Sentiment Classifier

A multi-class sentiment analysis system that classifies a sentence as **Positive**, **Negative**, **Neutral**, or **Mixed** (has both a positive and a negative part).

Built with Python, pandas, scikit-learn, NLTK, matplotlib and seaborn as part of an AI internship task.

## How it works

1. **Preprocessing** (`utils.py`): lowercase, remove punctuation, tokenize, remove stopwords, lemmatize. Words like `but`, `not`, `no`, `however` and `although` are deliberately kept, because the Mixed class depends on them.
2. **Features**: TF-IDF (turns text into numbers).
3. **Model**: Logistic Regression.
4. **Evaluation**: 80/20 train/test split, then accuracy, precision, recall and F1-score.

## Installation

1. Install Python 3.8 or newer.
2. Install the libraries:

```
python -m pip install -r requirements.txt
```

3. Download the NLTK data (one time only):

```
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

## How to run

Open a terminal inside the `Sentiment_Classifier` folder.

**Train the model and predict one sentence:**

```
python model.py
```

This trains the model, prints the evaluation results, saves `model.pkl`, `vectorizer.pkl` and `confusion_matrix.png`, then asks you for a sentence.

**Use the menu (needs `model.pkl` from the step above):**

```
python app.py
```

Menu options: predict one sentence, predict sentences from a CSV file, export predictions to `results.csv`, or quit.

**Batch prediction:**

```
python batch_predict.py
```

Predicts every sentence in `new_sentences.csv`.

## Example output

```
Enter your sentence: I like the features but the app is very slow
Predicted Sentiment: Mixed

Confidence for each class:
  Mixed: 48.3%
  Negative: 18.2%
  Neutral: 12.5%
  Positive: 21.0%
```

(Your exact percentages will differ.)

## Results

Tested on 20 held-out sentences (5 per class):

| Metric | Score |
|--------|-------|
| Accuracy | 0.75 |

| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| Mixed | 0.60 | 0.60 | 0.60 |
| Negative | 0.80 | 0.80 | 0.80 |
| Neutral | 1.00 | 0.80 | 0.89 |
| Positive | 0.67 | 0.80 | 0.73 |

Confusion matrix: see `confusion_matrix.png`.

## Honest note about the small dataset

The dataset has only 100 sentences (25 per class), and I wrote them myself, so they are simple and repetitive. Because of this:

- The test set is only 20 sentences, so one wrong prediction changes accuracy by 5 points. The scores are rough and can change a lot with a different split.
- The first version of the dataset scored only 0.50. Most sentiment words appeared just once, so the model could not learn from them. I revised the dataset so common sentiment words repeat across topics, and the score rose to 0.75. Note that the dataset was changed after seeing the first results.
- Mixed is the hardest class, because the model has to notice both a positive and a negative part.
- The model will probably struggle with sarcasm, long sentences, or words it has never seen.

A larger dataset with more varied, real-world sentences would improve results.

## Folder structure

```
Sentiment_Classifier/
  dataset.csv          100 labeled sentences
  utils.py             text preprocessing
  model.py             train, evaluate, predict, save model
  app.py               simple menu
  batch_predict.py     predict many sentences at once
  new_sentences.csv    sample sentences for batch prediction
  results.csv          exported predictions
  confusion_matrix.png confusion matrix image
  model.pkl            saved model
  vectorizer.pkl       saved TF-IDF vectorizer
  test_utils.py        quick test of preprocessing
  requirements.txt     libraries needed
  README.md            this file
```