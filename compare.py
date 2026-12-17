"""Compare the models on the validation set. The test set is not used here.

Usage: python compare.py (about 20 minutes without a GPU)
"""

import json
from pathlib import Path

import keras

from sentiment.data import SEED, load_reviews, split
from sentiment.models import LSTMClassifier, build_baseline
from sentiment.plots import plot_comparison

SHORT_REVIEW_WORDS = 60
EXAMPLES = [
    "This movie was absolutely amazing and I loved every minute of it.",
    "The movie was terrible, boring, and a complete waste of time.",
    "The film was good and I enjoyed watching it.",
    "I hated this movie. It was disappointing and poorly made.",
]


def main():
    train, val, _ = split(load_reviews())
    labels = val["label"].to_numpy()
    short = (val["review"].str.split().str.len() <= SHORT_REVIEW_WORDS).to_numpy()
    results = {}

    def record(name, predict):
        correct = (predict(val["review"]) >= 0.5) == labels
        results[name] = {
            "accuracy": round(float(correct.mean()), 4),
            "short_accuracy": round(float(correct[short].mean()), 4),
            "examples": [round(float(p), 3) for p in predict(EXAMPLES)],
        }
        print(name, results[name])

    for name, masking in [("LSTM without masking", False), ("LSTM with masking", True)]:
        keras.utils.set_random_seed(SEED)
        record(name, LSTMClassifier(masking).fit(train, val).predict_proba)

    baseline = build_baseline().fit(train["review"], train["label"])
    record(
        "TF-IDF + Logistic Regression",
        lambda texts: baseline.predict_proba(texts)[:, 1],
    )

    plot_comparison(results)
    Path("results").mkdir(exist_ok=True)
    Path("results/comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
