"""Train the best model from compare.py and test it once on unseen reviews.

Usage: python train.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from sentiment.data import load_reviews, split
from sentiment.models import build_baseline
from sentiment.plots import plot_confusion_matrix, plot_top_words

MODEL_PATH = Path("models/sentiment_model.joblib")


def main():
    train, _, test = split(load_reviews())
    print(f"Training on {len(train):,} reviews, testing on {len(test):,}")

    model = build_baseline().fit(train["review"], train["label"])
    probabilities = model.predict_proba(test["review"])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["label"], predictions).ravel()
    results = {
        "accuracy": round(accuracy_score(test["label"], predictions), 4),
        "f1": round(f1_score(test["label"], predictions), 4),
        "roc_auc": round(roc_auc_score(test["label"], probabilities), 4),
        "correct_negative": int(tn),
        "correct_positive": int(tp),
        "negative_called_positive": int(fp),
        "positive_called_negative": int(fn),
    }
    print(json.dumps(results, indent=2))

    vectorizer, classifier = model[0], model[1]
    weights = pd.Series(
        classifier.coef_[0], index=vectorizer.get_feature_names_out()
    )
    plot_top_words(weights)
    plot_confusion_matrix(test["label"], predictions)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    Path("results").mkdir(exist_ok=True)
    Path("results/test.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
