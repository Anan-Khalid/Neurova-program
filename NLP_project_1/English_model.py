"""
English_model.py
================

English sentiment model (classical NLP): Positive / Negative.

This file does NOT train anything. Training happens in
`Training_english_model.ipynb`, which saves a "weights" file:

    English_model_weights.pkl

That file is a dictionary made with joblib:

    {
        "model"             : sklearn Pipeline = TfidfVectorizer -> classifier,
        "classes"           : the labels the model can predict,
        "preprocess_options": settings used during training (e.g. use_pos=True),
        "metrics"           : scores measured on the held-out test set,
    }

`EnglishSentimentModel` loads that file and gives one simple method:

    model = EnglishSentimentModel()
    model.predict("This movie was great!")      # -> "Positive"

IMPORTANT: prediction uses the SAME preprocessing function and the SAME
options that were used in training (they are read from the weights file).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib

from Preprocessing_pipeline import preprocess_english

# The weights file is expected to sit next to this script.
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "English_model_weights.pkl"


class EnglishSentimentModel:
    """Predicts the sentiment of an English text."""

    def __init__(self, weights_path: Optional[str] = None) -> None:
        """
        Load the trained model from disk.

        Parameters
        ----------
        weights_path : path to the .pkl file. If None, the default file next
                       to this script is used.
        """
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Weights file not found: {path}\n"
                f"Run 'Training_english_model.ipynb' first to train the model and create it."
            )
        bundle = joblib.load(path)
        self.pipeline = bundle["model"]                       # TF-IDF + classifier
        self.classes = list(bundle["classes"])
        self.preprocess_options: dict = bundle.get("preprocess_options", {})
        self.metrics: dict = bundle.get("metrics", {})

    # ------------------------------------------------------------------
    def preprocess(self, text: str) -> str:
        """Clean one raw text with the same settings used in training."""
        return preprocess_english(text, **self.preprocess_options)

    def predict(self, text: str) -> str:
        """
        Predict the sentiment of ONE text.

        Returns
        -------
        One of the model's classes, for example "Positive" or "Negative".
        Returns "Unknown" if the text has no usable English words left after
        cleaning (for example, only numbers or emojis).
        """
        cleaned = self.preprocess(text)
        if not cleaned:
            return "Unknown"
        return str(self.pipeline.predict([cleaned])[0])

    def predict_proba(self, text: str) -> Optional[Dict[str, float]]:
        """
        Probability of each class, e.g. {"Negative": 0.12, "Positive": 0.88}.

        Returns None if the saved classifier cannot give probabilities
        (for example LinearSVC) or if the cleaned text is empty.
        """
        cleaned = self.preprocess(text)
        if not cleaned or not hasattr(self.pipeline, "predict_proba"):
            return None
        probs = self.pipeline.predict_proba([cleaned])[0]
        return {str(c): float(p) for c, p in zip(self.pipeline.classes_, probs)}


if __name__ == "__main__":
    # Quick demo: python English_model.py
    demo = EnglishSentimentModel()
    for sentence in ["This movie was absolutely wonderful!", "I did not like it, a waste of time."]:
        print(f"{demo.predict(sentence):<9} <- {sentence}")
