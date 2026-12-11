"""
main.py
=======
    User text
       |
       v
    [Stage 1]  Language detection  ->  "Arabic" or "English"
       |
       +-- Arabic  -> Arabic_model.ArabicSentimentModel
       |
       +-- English -> English_model.EnglishSentimentModel
       |
       v
    Final output (exactly three lines):
        User Text : ...
        Language  : ...
        Sentiment : ...
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import joblib

from Arabic_model import ArabicSentimentModel
from English_model import EnglishSentimentModel
from Preprocessing_pipeline import preprocess_for_language_detection

LANGUAGE_WEIGHTS_PATH = Path(__file__).resolve().parent / "Language_classifier_weights.pkl"


class LanguageDetector:
    """
    Stage 1: decides whether a text is "Arabic" or "English".

    The weights file is made by Training_language_classifier.ipynb and has
    the same layout as the sentiment weights files (see English_model.py).
    """

    def __init__(self, weights_path: Optional[str] = None) -> None:
        path = Path(weights_path) if weights_path else LANGUAGE_WEIGHTS_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Weights file not found: {path}\n"
                "Run 'Training_language_classifier.ipynb' first to create it."
            )
        bundle = joblib.load(path)
        self.pipeline = bundle["model"]
        self.classes = list(bundle["classes"])

    def detect(self, text: str) -> Optional[str]:
        """Return "Arabic" or "English", or None if the text has no letters."""
        cleaned = preprocess_for_language_detection(text)
        if not cleaned:
            return None
        return str(self.pipeline.predict([cleaned])[0])


class MultilingualSentimentApp:
    """
    Connects the three models.
    """

    def __init__(self) -> None:
        self.language_detector = LanguageDetector()
        self.arabic_model = ArabicSentimentModel()
        self.english_model = EnglishSentimentModel()

    def analyze(self, text: str) -> Dict[str, str]:
        """
        Run the full pipeline on one text.

        Returns a dictionary with exactly the three required fields:
            {"User Text": ..., "Language": ..., "Sentiment": ...}
        """
        language = self.language_detector.detect(text)

        if language == "Arabic":                 # Stage 2A
            sentiment = self.arabic_model.predict(text)
        elif language == "English":              # Stage 2B
            sentiment = self.english_model.predict(text)
        else:                                    # nothing readable in the text
            language, sentiment = "Unknown", "Unknown"

        return {"User Text": text, "Language": language, "Sentiment": sentiment}


def display(result: Dict[str, str]) -> None:
    """Print the final output: User Text, Language, Sentiment."""
    print()
    print(f"User Text : {result['User Text']}")
    print(f"Language  : {result['Language']}")
    print(f"Sentiment : {result['Sentiment']}")
    print()


def main() -> None:
    app = MultilingualSentimentApp()

    # Mode 1: text given on the command line.
    if len(sys.argv) > 1:
        display(app.analyze(" ".join(sys.argv[1:])))
        return

    # Mode 2: interactive loop.
    print("Type a text in Arabic or English (or 'exit' to quit).")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"exit", "quit", "q"}:
            break
        if text:
            display(app.analyze(text))


if __name__ == "__main__":
    main()
