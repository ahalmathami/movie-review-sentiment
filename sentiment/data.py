"""Load, clean and split the IMDB movie reviews."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/IMDB Dataset.csv")
SEED = 42


def clean(texts):
    """Replace the HTML line breaks left in the reviews with spaces."""
    return pd.Series(texts).str.replace(r"<br\s*/?>", " ", regex=True).str.strip()


def load_reviews(path=DATA_PATH):
    """Return a DataFrame with a clean `review` and a `label` (1 = positive).

    Repeated reviews are removed so that the same text cannot appear in both
    the training and the test set.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. See 'Run it yourself' in README.md.")
    df = pd.read_csv(path)
    df["review"] = clean(df["review"])
    df["label"] = (df["sentiment"] == "positive").astype(int)
    return df.drop_duplicates("review", ignore_index=True)[["review", "label"]]


def split(df):
    """Return training (80%), validation (10%) and test (10%) DataFrames."""
    train, rest = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["label"], random_state=SEED
    )
    return train, val, test
