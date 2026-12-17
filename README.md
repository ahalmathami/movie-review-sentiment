<div align="center">

# 🎬 Movie Review Sentiment Analysis

**Is this IMDB review positive or negative? A simple model beats an LSTM.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

<img src="images/model_comparison.png" alt="Validation accuracy: LSTM without masking 52.9%, LSTM with masking 86.6%, TF-IDF with Logistic Regression 91.7%" width="700">

</div>

## Overview

This project classifies IMDB movie reviews as positive or negative. It compares a classic TF-IDF model with two LSTM networks, and shows how one setting, padding masks, decides whether the LSTM works at all.

## Results

The final model is TF-IDF with Logistic Regression, tested once on 4,959 reviews it had never seen:

| | Test set |
| --- | :---: |
| **Accuracy** | **91.7%** |
| F1 score | 0.918 |
| ROC-AUC | 0.972 |

| Predictions | What the model relies on |
| :---: | :---: |
| <img src="images/confusion_matrix.png" alt="Confusion matrix: 2,241 negative and 2,304 positive reviews predicted correctly, 414 mistakes"> | <img src="images/top_words.png" alt="Great, excellent and perfect push towards positive; worst, bad and awful push towards negative"> |

### Model comparison

Accuracy on the validation set:

| Model | All reviews | Short reviews (60 words or fewer) |
| --- | :---: | :---: |
| **TF-IDF + Logistic Regression** | **91.7%** | **91.2%** |
| LSTM with masking | 86.6% | 87.9% |
| LSTM without masking | 52.9% | 43.9% |

## Key findings

- **Padding can break an LSTM.** Every review is filled with zeros up to 300 words. Without masking, the LSTM reads all those zeros after the review ends, and it gave the same score to "I hated this movie" and "absolutely amazing". With `mask_zero=True` it skips them, and accuracy rises from 53% to 87%.
- **The simple model won.** It is more accurate than the LSTM, trains in under a minute on a CPU, and its decisions can be read directly from the word weights.
- **Cleaning mattered.** 58% of the reviews contained HTML tags, and 418 were repeated. The repeats were removed before splitting.

## Run it yourself

You need Python 3.11 or later, in a version [supported by TensorFlow](https://www.tensorflow.org/install/pip).

1. Download `IMDB Dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and put it in the `data/` folder.
2. Install the requirements:

   ```bash
   python -m venv .venv

   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux

   pip install -r requirements.txt
   ```

3. Train the final model and try it:

   ```bash
   python train.py
   python predict.py "I hated this movie. It was disappointing and poorly made."
   # Negative (99.9%): I hated this movie. It was disappointing and poorly made.
   ```

To repeat the full comparison, run `python compare.py`. It takes about 20 minutes without a GPU.

## Project structure

```text
├── train.py             Trains and tests the final model
├── predict.py           Predicts the sentiment of any review
├── compare.py           Compares the three models
├── exploration.ipynb    Data exploration
├── sentiment/
│   ├── data.py          Loading, cleaning and splitting
│   ├── models.py        The models compared
│   └── plots.py         Charts
├── results/             All scores from the last run
└── images/              Charts used in this page
```

## Limitations

- **Negation and subtle wording are hard.** The model calls "Not bad at all" negative, because it mostly weighs single words and pairs.
- The LSTMs are small and were not tuned. With more training, the unmasked one might still improve.
- It only understands English, and it was trained on movie reviews only.

## Data

[IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), based on Maas et al., [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/) (2011).
