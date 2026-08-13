"""Core ML pipeline for SMS spam classification."""

import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from utils import (
    load_sms_spam,
    load_alternative_datasets,
    preprocess_pipeline,
    plot_confusion_matrix,
    plot_top_words,
    plot_label_distribution,
    plot_frequency_comparison,
)

warnings.filterwarnings("ignore")

RNG = np.random.RandomState(42)


class SpamDetector:
    """End-to-end spam/ham classifier."""
    def __init__(
        self,
        data_dir: str = "data",
        test_size: float = 0.20,
        max_features: int = 5000,
        use_stopwords: bool = True,
    ):
        self.data_dir = data_dir
        self.test_size = test_size
        self.max_features = max_features
        self.use_stopwords = use_stopwords

        # Will be populated during run
        self.df: Optional[pd.DataFrame] = None
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.feature_names: Optional[np.ndarray] = None

        # Trained models
        self.models: dict = {}
        self.results: dict = {}

        # Best model (selected by validation F1)
        self.best_model_name: Optional[str] = None
        self.best_model: Optional[object] = None

    # -- 1.  Data ----------------------------------------------

    def load_data(self, show_info: bool = True) -> pd.DataFrame:
        """Download / load the SMS Spam Collection and show basic stats."""
        print("=" * 60)
        print("  STEP 1 - Loading the SMS Spam Collection")
        print("=" * 60)

        self.df = load_sms_spam(self.data_dir)

        if show_info:
            print(f"\n  Shape:        {self.df.shape}")
            print(f"  HAM (0):      {(self.df['label'] == 0).sum():,}")
            print(f"  SPAM (1):     {(self.df['label'] == 1).sum():,}")
            print(f"  Spam ratio:   {self.df['label'].mean():.2%}")
            print(f"\n  {self.df.head(3).to_string(index=False)}\n")

        # Quick optional EDA
        plot_label_distribution(self.df, save_path="results/label_distribution.png")
        plot_frequency_comparison(self.df, save_path="results/word_freq_comparison.png")

        return self.df

    # -- 2.  Preprocessing & Vectorisation ---------------------

    def preprocess(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Clean text, compute TF-IDF features, and train/test split."""
        print("\n" + "=" * 60)
        print("  STEP 2 - Preprocessing & TF-IDF Vectorisation")
        print("=" * 60)

        # Apply cleaning pipeline
        print("  [1/3] Cleaning text ...")
        self.df["clean_text"] = self.df["text"].apply(
            lambda t: preprocess_pipeline(t, do_remove_stopwords=self.use_stopwords)
        )

        # TF-IDF vectorisation
        print("  [2/3] Fitting TF-IDF vectoriser ...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),           # unigrams + bigrams
            min_df=2,                     # ignore terms that appear in <2 docs
            max_df=0.95,                  # ignore terms in >95 % of docs (corpus-specific stopwords)
            sublinear_tf=True,            # use 1 + log(tf)
        )
        X = self.vectorizer.fit_transform(self.df["clean_text"])
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())

        # Labels
        y = self.df["label"].values

        # Train / test split (stratified to preserve class ratio)
        print("  [3/3] Splitting into train/test sets ...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=RNG.randint(2**31),
            stratify=y,
        )
        print(f"  Train size: {self.X_train.shape[0]:,}  |  "
              f"Test size: {self.X_test.shape[0]:,}\n")

        return self.X_train, self.X_test, self.y_train, self.y_test

    # -- 3.  Model Training ------------------------------------

    def train_models(self) -> dict:
        """Train Naive Bayes, Logistic Regression (and optionally SVM) on the
        same train set, storing each in ``self.models``.

        Returns
        -------
        dict
            ``{model_name: fitted_estimator}``
        """
        print("=" * 60)
        print("  STEP 3 - Training Models")
        print("=" * 60)

        models_to_train = {
            "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
            "Logistic Regression": LogisticRegression(
                C=1.0,
                solver="liblinear",
                max_iter=500,
                random_state=42,
            ),
        }

        # Uncomment to include SVM as a 3rd comparison
        # models_to_train["Linear SVM"] = LinearSVC(C=1.0, max_iter=10_000, random_state=42)

        for name, model in models_to_train.items():
            print(f"  Training {name} ...")
            model.fit(self.X_train, self.y_train)
            self.models[name] = model

        print()
        return self.models

    # -- 4.  Evaluation ----------------------------------------

    def evaluate_models(self, save_plots: bool = True) -> pd.DataFrame:
        """Evaluate every trained model on the held-out test set.

        Collects accuracy, precision, recall, F1, and the full
        classification report.  Also prints confusion matrices and
        most-important-word plots.
        """
        print("=" * 60)
        print("  STEP 4 - Evaluation")
        print("=" * 60)

        rows = []
        for name, model in self.models.items():
            y_pred = model.predict(self.X_test)

            acc  = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred)
            rec  = recall_score(self.y_test, y_pred)
            f1   = f1_score(self.y_test, y_pred)

            rows.append({
                "Model":        name,
                "Accuracy":     round(acc, 4),
                "Precision":    round(prec, 4),
                "Recall":       round(rec, 4),
                "F1-score":     round(f1, 4),
            })

            # Full classification report (prints to stdout)
            print(f"\n  -- {name} --")
            print(classification_report(
                self.y_test, y_pred,
                target_names=["HAM", "SPAM"],
            ))

            # Confusion matrix figure
            if save_plots:
                model_slug = name.lower().replace(" ", "_")
                plot_confusion_matrix(
                    self.y_test, y_pred,
                    model_name=name,
                    save_path=f"results/confusion_matrix_{model_slug}.png",
                )

        # Summary table
        results_df = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
        print(f"\n  {'-' * 64}")
        print("  Model comparison - test set")
        print(f"  {'-' * 64}")
        print(results_df.to_string(index=False))
        print(f"  {'-' * 64}\n")

        self.results = results_df.set_index("Model").to_dict(orient="index")

        # Select best model by F1 (default to Logistic Regression on tie)
        self.best_model_name = results_df.iloc[0]["Model"]
        self.best_model = self.models[self.best_model_name]
        print(f"  OK Best model: {self.best_model_name}\n")

        return results_df

    # -- 5.  Word-importance analysis ---------------------------

    def analyse_feature_importance(self, top_n: int = 20) -> None:
        """Show top-*n* words most indicative of SPAM vs HAM using the
        coefficients of the logistic regression model."""
        if "Logistic Regression" not in self.models:
            print("[!] Logistic Regression not trained - skipping feature analysis.")
            return

        lr = self.models["Logistic Regression"]
        coef = lr.coef_.ravel()  # shape (n_features,)

        plot_top_words(
            self.feature_names,
            coef,
            label="SPAM",
            top_n=top_n,
            title="Logistic Regression - Most Important Words per Class",
            save_path="results/top_words_lr.png",
        )

    # -- 6.  Prediction API -------------------------------------

    def predict_message(self, text: str, model_name: Optional[str] = None) -> str:
        """Classify a single message as ``"SPAM"`` or ``"HAM"``.

        Parameters
        ----------
        text : str
            Raw message to classify.
        model_name : str or None
            Which trained model to use.  If ``None``, the best-performing model
            (by F1 on the test set) is used.

        Returns
        -------
        str
            ``"SPAM"`` or ``"HAM"``.
        """
        if model_name is None:
            model = self.best_model
        else:
            model = self.models.get(model_name)
            if model is None:
                raise KeyError(
                    f"Model '{model_name}' not found. "
                    f"Trained models: {list(self.models.keys())}"
                )

        # Preprocess the same way as training data
        cleaned = preprocess_pipeline(text, do_remove_stopwords=self.use_stopwords)
        vec = self.vectorizer.transform([cleaned])

        pred = model.predict(vec)[0]
        return "SPAM" if pred == 1 else "HAM"

    # -- 7.  Persistence (save / load) ---------------------------

    def save(self, path: str = "spam_detector.pkl") -> str:
        """Serialise the full pipeline (vectoriser + models) to disk via pickle."""
        import pickle
        data = {
            "models": self.models,
            "best_model_name": self.best_model_name,
            "best_model": self.best_model,
            "vectorizer": self.vectorizer,
            "feature_names": self.feature_names,
            "use_stopwords": self.use_stopwords,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[OK] Pipeline saved to {path}")
        return path

    @classmethod
    def load(cls, path: str = "spam_detector.pkl") -> "SpamDetector":
        """Deserialise a previously saved pipeline."""
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        sd = cls(use_stopwords=data.get("use_stopwords", True))
        sd.models = data["models"]
        sd.best_model_name = data["best_model_name"]
        sd.best_model = data["best_model"]
        sd.vectorizer = data["vectorizer"]
        sd.feature_names = data["feature_names"]
        print(f"[OK] Pipeline loaded from {path}")
        return sd

    # -- 8.  Full pipeline runner -------------------------------

    def run_pipeline(self, quick: bool = False) -> pd.DataFrame:
        """Convenience method: load  ->  preprocess  ->  train  ->  evaluate.

        Parameters
        ----------
        quick : bool
            If True, skip EDA plots and feature analysis (faster runs).

        Returns
        -------
        pd.DataFrame
            Model comparison table.
        """
        # Make results directory
        Path("results").mkdir(exist_ok=True)

        self.load_data(show_info=True)

        # Only show dataset info in non-quick mode
        if not quick:
            alt = load_alternative_datasets()
            print("\n  Alternative datasets worth exploring:")
            for name, desc in alt.items():
                print(f"    * {name}: {desc}")

        self.preprocess()
        self.train_models()
        results = self.evaluate_models(save_plots=True)

        if not quick:
            self.analyse_feature_importance(top_n=20)

        print("=" * 60)
        print("  Pipeline complete OK")
        print("=" * 60)

        return results


# --------------------------------------------------------------
# 9.  Standalone convenience function
# --------------------------------------------------------------

_SINGLETON: Optional[SpamDetector] = None


def predict_message(text: str) -> str:
    """Convenience function - trains a quick pipeline and returns the prediction.

    Uses a module-level singleton so the model is only trained once per session.
    NOTE: In production you would pickle the trained ``SpamDetector`` and
    load it here instead of re-training every call.
    """
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = SpamDetector(max_features=5000, use_stopwords=True)
        _SINGLETON.run_pipeline(quick=True)
    return _SINGLETON.predict_message(text)


# -- 10. CLI entry point --------------------------------------

if __name__ == "__main__":
    import sys

    sd = SpamDetector()
    sd.run_pipeline(quick=False)

    # Interactive prediction demo
    print("\n  Enter a message to classify (or 'quit'):\n")
    for line in sys.stdin:
        msg = line.strip()
        if msg.lower() in ("quit", "exit", "q"):
            break
        if msg:
            result = sd.predict_message(msg)
            print(f"  *  \"{msg[:60]}{'...' if len(msg) > 60 else ''}\"   ->   {result}\n")
