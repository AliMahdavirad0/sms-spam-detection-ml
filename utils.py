"""Utility functions for dataset loading, text cleaning, and plots."""

import os
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

DATASET_URLS = {
    "sms_spam": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00228/smsspamcollection.zip"
    ),
}

SMS_SPAM_FILENAME = "SMSSpamCollection"


def download_sms_spam(cache_dir: str = "data") -> str:
    """Download the SMS Spam Collection from the UCI repo and cache it locally.

    Returns the path to the extracted ``SMSSpamCollection`` file.
    """
    cache = Path(cache_dir)
    cache.mkdir(exist_ok=True)
    target = cache / SMS_SPAM_FILENAME

    if target.exists():
        print(f"[OK] Cached dataset found at {target}")
        return str(target)

    url = DATASET_URLS["sms_spam"]
    print(f"[~] Downloading SMS Spam Collection from UCI ...")
    zip_path = cache / "smsspamcollection.zip"

    # Download
    urllib.request.urlretrieve(url, zip_path)

    # Extract (the zip contains several files; we only need SMSSpamCollection)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract(SMS_SPAM_FILENAME, path=cache)

    # Cleanup the zip
    zip_path.unlink()
    print(f"[OK] Extracted to {target}")
    return str(target)


def load_sms_spam(cache_dir: str = "data") -> pd.DataFrame:
    """Load the SMS Spam Collection into a labelled DataFrame (columns: label, text)."""
    path = download_sms_spam(cache_dir)
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
    )
    df["label"] = df["label"].map({"ham": 0, "spam": 1})  # 0 = HAM, 1 = SPAM
    return df


def load_alternative_datasets() -> dict:
    """Return info dict about other public spam/ham datasets (for reference only)."""
    return {
        "Enron Spam": (
            "~33 k emails, balanced (~50/50). "
            "https://www2.aueb.gr/users/ion/data/enron-spam/"
        ),
        "SpamAssassin Public Corpus": (
            "~6 k emails with headers. "
            "https://spamassassin.apache.org/old/publiccorpus/"
        ),
        "Twitter Spam (Kaggle)": (
            "~15 k tweets labelled spam/ham. "
            "https://www.kaggle.com/datasets/ashokjangra/twitter-spam"
        ),
        "YouTube Spam Collection": (
            "~2 k comments, 5 data sets. "
            "https://archive.ics.uci.edu/dataset/403/youtube+spam+collection"
        ),
    }


def clean_text(text: str) -> str:
    """Basic text normalisation: lowercase, remove non-alpha, collapse whitespace."""
    text = text.lower()                                  # lowercase
    text = re.sub(r"[^a-zA-Z\s]", "", text)              # keep only letters + spaces
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


STOPWORDS = set("""
a about after again all also am an and any are as at be because been before being
between both but by came can come could did do does doing done during each few
for from further get got had has have having here how i if in into is it its
just like make may me might more most much must my never no now of on only or
other our out over re said same see should show shows side since so some still
such take than that the their them then there these they this those through too
under up upon very was way we were what when where which while who why will with
you your
""".split())


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Filter out common English stopwords from a token list."""
    return [t for t in tokens if t not in STOPWORDS]


def tokenize(text: str) -> List[str]:
    """Whitespace tokenization (assumes ``clean_text`` has been called)."""
    return text.split()


def preprocess_pipeline(text: str,
                        do_clean: bool = True,
                        do_remove_stopwords: bool = True) -> str:
    """Full preprocessing chain: clean  ->  tokenize  ->  (optionally remove stopwords)  ->  rejoin."""
    if do_clean:
        text = clean_text(text)
    tokens = tokenize(text)
    if do_remove_stopwords:
        tokens = remove_stopwords(tokens)
    return " ".join(tokens)


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          model_name: str = "Model",
                          save_path: Optional[str] = None) -> None:
    """Plot a clean confusion matrix with seaborn."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["HAM", "SPAM"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13, pad=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"[OK] Confusion matrix saved  ->  {save_path}")
    plt.close(fig)


def plot_top_words(feature_names: np.ndarray,
                   coefficients: np.ndarray,
                   label: str = "SPAM",
                   top_n: int = 20,
                   title: Optional[str] = None,
                   save_path: Optional[str] = None) -> None:
    """Horizontal bar chart of the top *top_n* words for a given class.

    Use with LogisticRegression coefficients (or Naive Bayes log-probabilities)
    to show which words are most indicative of each class.
    """
    # Sort by coefficient magnitude
    idx = np.argsort(coefficients)
    top_positive = idx[-top_n:]               # most indicative of SPAM
    top_negative = idx[:top_n]                # most indicative of HAM

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, indices, class_label in zip(
        axes, [top_positive, top_negative], ["SPAM", "HAM"]
    ):
        words = [feature_names[i] for i in indices]
        scores = [coefficients[i] for i in indices]
        colors = ["#d62728" if class_label == "SPAM" else "#2ca02c"] * top_n

        ax.barh(range(len(words)), scores, color=colors)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.set_title(f"Top-{top_n} words - {class_label}", fontsize=12)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.6)

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] Top-words plot saved  ->  {save_path}")
    plt.close(fig)


def plot_label_distribution(df: pd.DataFrame,
                            save_path: Optional[str] = None) -> None:
    """Pie + count bar for the label column."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))

    counts = df["label"].value_counts().sort_index()
    labels = ["HAM (0)", "SPAM (1)"]
    colors = ["#2ca02c", "#d62728"]

    # Pie
    ax1.pie(counts.values, labels=labels, autopct="%1.1f%%",
            colors=colors, startangle=90, wedgeprops={"edgecolor": "w"})
    ax1.set_title("Class Distribution", fontsize=12)

    # Bar
    ax2.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
    ax2.set_ylabel("Count")
    ax2.set_title(f"Total: {len(df):,} messages", fontsize=12)
    for i, v in enumerate(counts.values):
        ax2.text(i, v + 20, str(v), ha="center", fontsize=11)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"[OK] Distribution plot saved  ->  {save_path}")
    plt.close(fig)


def plot_frequency_comparison(df: pd.DataFrame,
                              top_n: int = 20,
                              save_path: Optional[str] = None) -> None:
    """Side-by-side bar charts of the most frequent words in spam vs ham."""
    from collections import Counter

    spam_texts = " ".join(df[df["label"] == 1]["text"].apply(
        lambda t: preprocess_pipeline(t))).split()
    ham_texts = " ".join(df[df["label"] == 0]["text"].apply(
        lambda t: preprocess_pipeline(t))).split()

    spam_freq = Counter(spam_texts).most_common(top_n)
    ham_freq = Counter(ham_texts).most_common(top_n)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, freq, title, color in zip(
        [ax1, ax2],
        [spam_freq, ham_freq],
        [f"Top-{top_n} words - SPAM", f"Top-{top_n} words - HAM"],
        ["#d62728", "#2ca02c"],
    ):
        words, counts = zip(*freq)
        ax.barh(range(len(words)), counts, color=color, edgecolor="white")
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[OK] Frequency comparison saved  ->  {save_path}")
    plt.close(fig)
