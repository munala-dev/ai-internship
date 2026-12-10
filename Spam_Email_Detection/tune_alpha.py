"""Try several alpha values using cross-validation on the TRAINING set only."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from train import prepare_data, split_data


def main():
    df = prepare_data()
    X_train, X_test, y_train, y_test = split_data(df)  # X_test is NOT used here

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    alphas = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]

    print("\nCross-validation on the training set (spam class)")
    print("alpha   precision   recall   f1")
    for alpha in alphas:
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("model", MultinomialNB(alpha=alpha)),
        ])
        scores = cross_validate(
            pipeline, X_train, y_train, cv=folds,
            scoring=["precision", "recall", "f1"],
        )
        print("{:<7} {:.3f}       {:.3f}    {:.3f}".format(
            alpha,
            scores["test_precision"].mean(),
            scores["test_recall"].mean(),
            scores["test_f1"].mean(),
        ))


if __name__ == "__main__":
    main()