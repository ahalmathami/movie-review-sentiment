"""The models compared in this project."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

VOCABULARY_SIZE = 20_000
MAX_WORDS = 300


def build_baseline():
    """TF-IDF on words and word pairs, followed by Logistic Regression."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        LogisticRegression(C=10, solver="liblinear"),
    )


class LSTMClassifier:
    """Word embeddings followed by an LSTM.

    Reviews shorter than MAX_WORDS are padded with zeros at the end. With
    `masking=True` the LSTM skips that padding. Without it, the LSTM reads
    hundreds of empty steps after a short review and forgets what it said.
    """

    def __init__(self, masking=True):
        self.masking = masking

    def fit(self, train, val):
        import keras

        self.vectorizer = keras.layers.TextVectorization(
            max_tokens=VOCABULARY_SIZE, output_sequence_length=MAX_WORDS
        )
        self.vectorizer.adapt(train["review"].to_numpy(dtype=str))

        self.network = keras.Sequential(
            [
                keras.Input(shape=(MAX_WORDS,), dtype="int64"),
                keras.layers.Embedding(VOCABULARY_SIZE, 64, mask_zero=self.masking),
                keras.layers.LSTM(64),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        self.network.compile(
            optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
        )
        # Stop when the validation loss stops improving and keep the best epoch.
        stop = keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
        self.history = self.network.fit(
            self._to_tokens(train["review"]),
            train["label"].to_numpy(),
            validation_data=(self._to_tokens(val["review"]), val["label"].to_numpy()),
            epochs=8,
            batch_size=128,
            callbacks=[stop],
            verbose=2,
        ).history
        return self

    def _to_tokens(self, texts):
        return np.asarray(self.vectorizer(np.asarray(texts, dtype=str)))

    def predict_proba(self, texts):
        """Return the probability that each review is positive."""
        return self.network.predict(
            self._to_tokens(texts), batch_size=256, verbose=0
        ).ravel()
