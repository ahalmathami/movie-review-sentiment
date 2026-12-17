"""Predict the sentiment of a review written in English.

Usage: python predict.py "I loved this movie"
"""

import argparse
from pathlib import Path

import joblib

from sentiment.data import clean

MODEL_PATH = Path("models/sentiment_model.joblib")


def main():
    parser = argparse.ArgumentParser(description="Predict the sentiment of a review.")
    parser.add_argument("reviews", nargs="+", help="one or more reviews, in quotes")
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        parser.error("no trained model found, run 'python train.py' first")

    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(clean(args.reviews))[:, 1]
    for review, positive in zip(args.reviews, probabilities):
        label, confidence = (
            ("Positive", positive) if positive >= 0.5 else ("Negative", 1 - positive)
        )
        print(f"{label} ({confidence:.1%}): {review}")


if __name__ == "__main__":
    main()
