"""Charts used in the README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

IMAGES = Path("images")
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}
)


def _save(fig, name):
    IMAGES.mkdir(exist_ok=True)
    fig.savefig(IMAGES / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_comparison(results):
    """Compare accuracy on all validation reviews and on the short ones."""
    names = list(results)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, key, label, color in [
        (-0.2, "accuracy", "All reviews", BLUE),
        (0.2, "short_accuracy", "Short reviews (60 words or fewer)", ORANGE),
    ]:
        bars = ax.bar(
            x + offset, [results[n][key] for n in names], 0.38, label=label, color=color
        )
        ax.bar_label(bars, fmt="{:.1%}", padding=2)
    ax.set_xticks(x, names)
    ax.set(title="Validation accuracy", ylim=(0, 1.12), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    _save(fig, "model_comparison.png")


def plot_confusion_matrix(y_true, predictions):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        colorbar=False,
        values_format=",d",
        ax=ax,
    )
    ax.set(title="Test set predictions", xlabel="Predicted", ylabel="Actual")
    ax.spines[:].set_visible(False)
    _save(fig, "confusion_matrix.png")


def plot_top_words(weights, count=10):
    """Show the words that push a review most towards each class."""
    ordered = weights.sort_values()
    top = ordered.iloc[[*range(count), *range(-count, 0)]]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.barh(top.index, top, color=[ORANGE if w < 0 else BLUE for w in top])
    ax.axvline(0, color="black", lw=0.8)
    ax.tick_params(axis="y", labelsize=9)
    ax.set(title="Most influential words", xlabel="Negative  <  weight  >  Positive")
    _save(fig, "top_words.png")
