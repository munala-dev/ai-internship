# Spam Message Detection System

A machine learning project that classifies a text message as **Spam** or **Not Spam (Ham)**. It includes a training script, a command-line predictor and a Streamlit web app.

**Live demo:** [munala-spam-detector.streamlit.app](https://munala-spam-detector.streamlit.app/)

## Overview

The model is trained on the SMS Spam Collection dataset. Text is cleaned lightly, converted to numbers with TF-IDF, and classified with Multinomial Naive Bayes. The whole pipeline is saved in one file, so prediction uses exactly the same vocabulary as training.

## Features

- Loads both the UCI and the Kaggle versions of the dataset
- Light text cleaning that keeps numbers and words like "free", "win" and "txt"
- Duplicate messages removed before the split, so no message is in both train and test
- Stratified 80/20 train/test split (`random_state=42`)
- TF-IDF + Multinomial Naive Bayes in one scikit-learn `Pipeline` (no data leakage)
- Naive Bayes `alpha` chosen with 5-fold cross-validation on the training set only
- Evaluation report and confusion matrix image saved to `outputs/`
- Command-line predictor with spam probability
- Streamlit web app with examples, colored results and input checks

## Tech Stack

Python, Pandas, NumPy, scikit-learn, joblib, Matplotlib, Streamlit

## Dataset

**SMS Spam Collection** from the UCI Machine Learning Repository (also available on Kaggle as `spam.csv`).

- 5,574 labeled English SMS messages: 4,827 ham and 747 spam
- Source credit: Almeida, T.A., Gomez Hidalgo, J.M., Yamakami, A. (2011), *Contributions to the study of SMS Spam Filtering: New Collection and Results*, ACM Symposium on Document Engineering
- **The data is imbalanced:** about 87% ham and 13% spam. A model that always answers "ham" would score about 88% accuracy and catch no spam, so accuracy alone is misleading. Spam recall is the number to watch.
- 443 duplicate messages were removed, leaving 5,129 (4,103 for training, 1,026 for testing).

## Project Structure

```
Spam_Email_Detection/
  data/spam.csv               the dataset
  model/spam_model.joblib     saved pipeline (TF-IDF + Naive Bayes)
  outputs/                    confusion_matrix.png, evaluation_report.txt
  screenshots/                images used in this README
  utils.py                    load_dataset() and clean_text()
  train.py                    train, evaluate, save the model
  tune_alpha.py               cross-validation to choose alpha
  predict.py                  command-line predictor
  app.py                      Streamlit web app
  requirements.txt            pinned library versions
  README.md
  .gitignore
```

## Installation (Windows)

Use a recent Python 3 (the pinned versions need Python 3.11 or newer).

```powershell
git clone https://github.com/munala-dev/ai-internship.git
cd ai-internship\Spam_Email_Detection
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to Use

**1. Train the model** (also saves the report, confusion matrix and model):

```powershell
python train.py
```

**2. Run the command-line predictor** (type `quit` to exit):

```powershell
python predict.py
```

**3. Run the Streamlit app:**

```powershell
python -m streamlit run app.py
```

The scikit-learn version used to load the model must match the one used to train it, so install from `requirements.txt` (scikit-learn 1.9.1).

## Evaluation Results

Measured on the 1,026 test messages the model never saw during training (Naive Bayes `alpha = 0.1`).

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Ham | 0.985 | 0.999 | 0.992 | 900 |
| Spam | 0.991 | 0.889 | 0.937 | 126 |
| **Accuracy** | | | **0.985** | 1026 |
| Macro average | 0.988 | 0.944 | 0.964 | 1026 |
| Weighted average | 0.985 | 0.985 | 0.985 | 1026 |

**Confusion matrix** (rows = true, columns = predicted):

| | Predicted ham | Predicted spam |
|---|---|---|
| **True ham** | 899 | 1 |
| **True spam** | 14 | 112 |

The model caught 112 of 126 spam messages and wrongly flagged 1 good message.

**Effect of tuning alpha:** with the default `alpha = 1.0`, accuracy was 0.948 and spam recall only 0.579 (73 of 126 caught). Choosing `alpha = 0.1` by cross-validation on the training set raised spam recall to 0.889 while keeping spam precision at 0.991.

![Evaluation results](screenshots/01_evaluation_results.png)

![Confusion matrix](screenshots/02_confusion_matrix.png)

## Sample Predictions

**Command line:**

![Command-line predictions](screenshots/03_cli_predictions.png)

**Streamlit app, spam message:**

![Streamlit spam result](screenshots/04_streamlit_spam.png)

**Streamlit app, not-spam message:**

![Streamlit not-spam result](screenshots/05_streamlit_not_spam.png)

## Limitations

- The model still misses about 11% of spam (14 of 126 in the test set) and can flag a normal message by mistake. Tricky or polite-sounding messages are the hardest.
- The data is a small collection of older English SMS messages. Modern spam, phishing emails and other languages may not be handled well.
- Naive Bayes looks at single words and ignores word order and context.
- The numbers in the Streamlit stat cards are typed into `app.py`, so they must be updated if the model is retrained.

## Future Improvements

- Try other models (Logistic Regression, Linear SVM) and compare them
- Add word pairs (bigrams) to the TF-IDF features
- Train on a larger, more recent dataset that includes emails
- Add a feature that shows which words pushed a message toward spam

## Author

**munala-dev**