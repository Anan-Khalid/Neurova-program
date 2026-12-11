"""
Preprocessing_pipeline.py
=========================

Shared text-preprocessing code for the Neurova AI "NLP Training Project 1".

The project has THREE classical-NLP models, and each one needs its own kind
of cleaning:

    1. Language detector (Arabic vs English)
       -> preprocess_for_language_detection()
    2. English sentiment model
       -> preprocess_english()
    3. Arabic sentiment model
       -> preprocess_arabic()

Every function takes ONE raw string and returns ONE cleaned string
(tokens joined by a single space). That string can go straight into
sklearn's TfidfVectorizer / CountVectorizer.

Why three different pipelines?
------------------------------
* Language detection  : stop words and spelling style are strong clues
  about the language, so we KEEP them. We only clean the noise.
* English sentiment   : lower-case, expand "n't", lemmatize with POS tags,
  remove stop words but KEEP negations ("not", "no", "never").
* Arabic sentiment    : remove diacritics, unify letter shapes, collapse
  elongation ("جمييييل"), remove stop words but KEEP negations ("لا", "لم"),
  then stem with the ISRI stemmer.

Pipeline steps (same order the course taught):
    normalization -> tokenization -> stop-word removal -> stemming/lemmatization

The training notebooks and the model classes all import from this file, so
training and prediction ALWAYS use exactly the same cleaning code.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import nltk
import pandas as pd
from nltk import WordNetLemmatizer, pos_tag, word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem.isri import ISRIStemmer

# ----------------------------------------------------------------------------
# 0. NLTK resources
# ----------------------------------------------------------------------------

# (path inside nltk_data, name to download). Both the new (3.9+) and the old
# names are listed so the code works with any recent NLTK version.
_NLTK_RESOURCES = [
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("tokenizers/punkt", "punkt"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
]


def ensure_nltk_resources() -> None:
    """Download the NLTK data we need, but only if it is missing."""
    for path, name in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_resources()

# ----------------------------------------------------------------------------
# 1. Regular expressions (compiled once, reused for every text)
# ----------------------------------------------------------------------------

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
HTML_RE = re.compile(r"<[^>]+>")                    # e.g. IMDB has "<br />"
MENTION_HASHTAG_RE = re.compile(r"[@#]\w+")
WHITESPACE_RE = re.compile(r"\s+")

# Arabic marks that carry no meaning for classification.
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
ARABIC_TATWEEL = "\u0640"                           # the stretching line "ـ"
# Everything that is NOT an Arabic letter (letters are U+0621 .. U+064A).
NON_ARABIC_LETTER_RE = re.compile(r"[^\u0621-\u064A\s]")
# Everything that is NOT a plain English letter.
NON_ENGLISH_LETTER_RE = re.compile(r"[^a-z\s]")


# ----------------------------------------------------------------------------
# 2. Small shared helpers
# ----------------------------------------------------------------------------

def _basic_clean(text) -> str:
    """
    Language-neutral cleaning used by every pipeline.

    * converts anything (even NaN/None) to a string
    * Unicode NFKC: turns odd presentation forms into normal letters
    * removes HTML tags, URLs, e-mails, @mentions and #hashtags
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_HASHTAG_RE.sub(" ", text)
    return text


def _squeeze_spaces(text: str) -> str:
    """Collapse any run of spaces/newlines/tabs into a single space."""
    return WHITESPACE_RE.sub(" ", text).strip()


# ----------------------------------------------------------------------------
# 3. LANGUAGE DETECTION preprocessing
# ----------------------------------------------------------------------------

def preprocess_for_language_detection(text) -> str:
    """
    Light cleaning for the Arabic-vs-English classifier.

    We deliberately do NOT remove stop words or stem here. Words such as
    "the", "is", "في", "من" are among the best clues about the language.
    Stemming would also be language-specific, which makes no sense when we
    do not know the language yet.

    Steps: basic clean -> lower-case -> remove diacritics/tatweel ->
           shorten stretched letters ("gooood" -> "good") ->
           remove digits and punctuation -> collapse spaces.

    >>> preprocess_for_language_detection("Hello!!! Visit https://x.com 123")
    'hello visit'
    """
    text = _basic_clean(text).lower()
    text = ARABIC_DIACRITICS_RE.sub("", text).replace(ARABIC_TATWEEL, "")
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)      # 3+ same letters -> 2
    # \w also matches digits and "_", so we remove those two explicitly.
    text = re.sub(r"[^\w\s]|_|\d", " ", text)
    return _squeeze_spaces(text)


# ----------------------------------------------------------------------------
# 4. ENGLISH sentiment preprocessing
# ----------------------------------------------------------------------------

# Negations flip the meaning of a sentence ("not good" != "good").
# NLTK lists them as stop words, so we take them OUT of the stop-word list.
ENGLISH_NEGATIONS = {
    "no", "nor", "not", "never", "neither", "none", "nothing", "nobody",
    "without", "cannot", "against",
}


@lru_cache(maxsize=1)
def _english_stopwords() -> frozenset:
    """NLTK English stop words minus the negation words (built once)."""
    return frozenset(set(stopwords.words("english")) - ENGLISH_NEGATIONS)


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def get_wordnet_pos(tag: str) -> str:
    """
    Convert a Penn-Treebank POS tag (from nltk.pos_tag) into the tag that
    WordNetLemmatizer understands. Same idea as get_pos() in the course notes.

        J* -> adjective, V* -> verb, R* -> adverb, N* (and others) -> noun
    """
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def _expand_english_contractions(text: str) -> str:
    """
    "didn't" -> "did not", "can't" -> "can not", "won't" -> "will not".
    Done BEFORE we strip punctuation, otherwise the negation would be lost
    (the apostrophe removal would turn "didn't" into "didn" + "t").
    """
    text = text.replace("\u2019", "'").replace("\u2018", "'")   # curly quotes
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b|\bcannot\b", "can not", text)
    text = re.sub(r"\bain't\b", "is not", text)
    text = re.sub(r"n't\b", " not", text)
    return text


def clean_english(text) -> str:
    """Normalization step for English (everything before tokenization)."""
    text = _basic_clean(text).lower()
    text = _expand_english_contractions(text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)       # "soooo" -> "soo"
    text = NON_ENGLISH_LETTER_RE.sub(" ", text)      # keep a-z only
    return _squeeze_spaces(text)


def preprocess_english(text, use_pos: bool = True) -> str:
    """
    Full English pipeline for sentiment analysis.

    1. normalization   : clean_english()
    2. tokenization    : nltk.word_tokenize
    3. lemmatization   : WordNetLemmatizer (with POS tags if use_pos=True,
                         which is more accurate but slower)
    4. stop words      : removed, except negations; 1-letter tokens dropped

    Parameters
    ----------
    text    : raw review text
    use_pos : True  -> POS-aware lemmas ("running" -> "run", "better" -> "good")
              False -> faster, noun-only lemmas

    >>> preprocess_english("I didn't like this movie. It was NOT good!!!")
    'not like movie not good'
    """
    cleaned = clean_english(text)
    if not cleaned:
        return ""

    tokens = word_tokenize(cleaned)
    stop = _english_stopwords()
    lemmatizer = _lemmatizer()

    if use_pos:
        # Tag the FULL token list first: the tagger needs the neighbours.
        tagged = pos_tag(tokens)
        pairs = [(w, lemmatizer.lemmatize(w, get_wordnet_pos(t))) for w, t in tagged]
    else:
        pairs = [(w, lemmatizer.lemmatize(w)) for w in tokens]

    # Stop-word test is done on the original word, as in the course notes.
    kept = [lemma for word, lemma in pairs if word not in stop and len(lemma) > 1]
    return " ".join(kept)


# ----------------------------------------------------------------------------
# 5. ARABIC sentiment preprocessing
# ----------------------------------------------------------------------------

def normalize_arabic_letters(text: str) -> str:
    """
    Unify letters that people write in different ways:

        أ إ آ ٱ -> ا      (all alef forms)
        ى       -> ي      (alef maqsura -> ya)
        ة       -> ه      (ta marbuta -> ha)
        ؤ       -> و      ئ -> ي   (hamza carriers)
    """
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    return text


def strip_arabic_marks(text: str) -> str:
    """Remove diacritics (tashkeel) and the tatweel stretching character."""
    return ARABIC_DIACRITICS_RE.sub("", text).replace(ARABIC_TATWEEL, "")


# Negation words that NLTK lists as stop words (plus a few it forgets).
# They flip sentiment ("لا يعجبني" = "I don't like it"), so we KEEP them.
ARABIC_NEGATIONS = [
    "لا", "لم", "لن", "ما", "ليس", "ليست", "ليسوا", "لست",
    "غير", "بدون", "بلا", "عدم", "ولا",
]


@lru_cache(maxsize=1)
def _arabic_stopwords() -> frozenset:
    """
    NLTK Arabic stop words, normalized the SAME way as our text
    (otherwise "إلى" would never match the normalized token "الي"),
    minus the negation words (built once).
    """
    def norm(word: str) -> str:
        return normalize_arabic_letters(strip_arabic_marks(word))

    stop = {norm(w) for w in stopwords.words("arabic")}
    keep = {norm(w) for w in ARABIC_NEGATIONS}
    return frozenset(stop - keep)


@lru_cache(maxsize=1)
def _arabic_stemmer() -> ISRIStemmer:
    return ISRIStemmer()


def clean_arabic(text) -> str:
    """Normalization step for Arabic (everything before tokenization)."""
    text = _basic_clean(text)
    text = strip_arabic_marks(text)
    text = normalize_arabic_letters(text)
    text = re.sub(r"(.)\1{2,}", r"\1", text)         # "جمييييل" -> "جميل"
    text = NON_ARABIC_LETTER_RE.sub(" ", text)       # keep Arabic letters only
    return _squeeze_spaces(text)


def preprocess_arabic(text, use_stemming: bool = True) -> str:
    """
    Full Arabic pipeline for sentiment analysis.

    1. normalization  : clean_arabic()
    2. tokenization   : split on spaces (Arabic words are space-separated;
                        no extra NLTK data needed)
    3. stop words     : NLTK Arabic list minus negations; 1-letter tokens dropped
    4. stemming       : ISRIStemmer (the Arabic stemmer from the course notes)

    Parameters
    ----------
    text         : raw review text
    use_stemming : True  -> reduce words to roots (smaller vocabulary)
                   False -> keep the normalized words (sometimes more accurate
                   on dialect text; compare both in the notebook)
    """
    cleaned = clean_arabic(text)
    if not cleaned:
        return ""

    stop = _arabic_stopwords()
    tokens = [w for w in cleaned.split() if w not in stop and len(w) > 1]

    if use_stemming:
        stemmer = _arabic_stemmer()
        tokens = [stemmer.stem(w) for w in tokens]
        tokens = [w for w in tokens if len(w) > 1]
    return " ".join(tokens)


# ----------------------------------------------------------------------------
# 6. Run a pipeline on many texts (fast)
# ----------------------------------------------------------------------------

def _process_chunk(chunk: List[str], func: Callable, kwargs: dict) -> List[str]:
    return [func(t, **kwargs) for t in chunk]


def preprocess_corpus(
    texts: Iterable,
    func: Callable,
    n_jobs: int = -1,
    chunk_size: int = 500,
    **kwargs,
) -> List[str]:
    """
    Apply one of the preprocess_* functions to many texts.

    Work is split into chunks and run on several CPU cores with joblib.
    Order is kept: output[i] belongs to texts[i].

    Example (not run as a doctest)
    -------
        clean = preprocess_corpus(df["review"], preprocess_english, use_pos=True)
    """
    from joblib import Parallel, delayed

    texts = list(texts)
    if n_jobs == 1 or len(texts) < 2 * chunk_size:
        return _process_chunk(texts, func, kwargs)

    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_process_chunk)(c, func, kwargs) for c in chunks
    )
    return [item for part in results for item in part]


# ----------------------------------------------------------------------------
# 7. Dataset helpers (used by the three training notebooks)
# ----------------------------------------------------------------------------

_TEXT_COLUMN_NAMES = [
    "review", "reviews", "review_description", "review_text", "text",
    "comment", "comments", "content", "sentence", "description", "tweet",
]
_LABEL_COLUMN_NAMES = [
    "sentiment", "label", "labels", "rating", "rate", "polarity",
    "class", "stars", "score", "target",
]


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    """Read a CSV; try the encodings that Arabic/English datasets usually use."""
    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "cp1256", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            last_error = error
    raise ValueError(f"Could not read {path}: {last_error}")


def _pick_column(columns, wanted_names) -> Optional[str]:
    """Return the first column whose lower-cased name is in wanted_names."""
    lowered = {str(c).strip().lower(): c for c in columns}
    for name in wanted_names:
        if name in lowered:
            return lowered[name]
    return None


def load_text_dataset(
    path,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load a Kaggle text dataset (one CSV file, or a folder of CSV files).

    Returns a DataFrame with the columns:
        text       : the raw text
        label_raw  : the original label/rating (None if no label column found)

    Column names are guessed automatically. If the guess is wrong, pass
    text_col= / label_col= explicitly.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.rglob("*.csv"))
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(
            f"'{path}' not found. Download the dataset from Kaggle and put the "
            "CSV file(s) there (see the notebook's Configuration cell)."
        )
    if not files:
        raise FileNotFoundError(f"No .csv files found inside '{path}'.")

    frames = []
    for file in files:
        raw = _read_csv_any_encoding(file)
        t_col = text_col or _pick_column(raw.columns, _TEXT_COLUMN_NAMES)
        if t_col is None:
            # Fallback: the text column is usually the one with the longest strings.
            object_cols = [c for c in raw.columns if raw[c].dtype == object]
            if not object_cols:
                continue
            t_col = max(object_cols, key=lambda c: raw[c].astype(str).str.len().mean())
        l_col = label_col or _pick_column(raw.columns, _LABEL_COLUMN_NAMES)
        part = pd.DataFrame({
            "text": raw[t_col],
            "label_raw": raw[l_col] if l_col is not None else None,
        })
        print(f"[load] {file.name}: {len(part):,} rows | text='{t_col}' | label='{l_col}'")
        frames.append(part)

    data = pd.concat(frames, ignore_index=True)
    data = data.dropna(subset=["text"])
    data["text"] = data["text"].astype(str)
    return data


# Words (lower-case) that we accept as sentiment labels in the raw data.
_LABEL_WORDS = {
    "positive": "Positive", "pos": "Positive", "good": "Positive",
    "ايجابي": "Positive", "إيجابي": "Positive", "ايجابية": "Positive",
    "negative": "Negative", "neg": "Negative", "bad": "Negative",
    "سلبي": "Negative", "سلبية": "Negative",
    "neutral": "Neutral", "mixed": "Neutral", "محايد": "Neutral", "متوسط": "Neutral",
}


def normalize_sentiment_labels(raw_labels: pd.Series) -> pd.Series:
    """
    Turn whatever the dataset uses into  "Positive" / "Neutral" / "Negative".

    Handled automatically:
        words    : positive / negative / neutral (and Arabic equivalents)
        {0, 1}   : 0 = Negative, 1 = Positive
        {-1,0,1} : -1 = Negative, 0 = Neutral, 1 = Positive
        1..5     : 1-2 = Negative, 3 = Neutral, 4-5 = Positive (star ratings)

    If your dataset uses something else, change the mapping in the notebook.
    """
    numeric = pd.to_numeric(raw_labels, errors="coerce")
    if numeric.notna().all():                       # purely numeric labels
        values = set(numeric.unique())
        if values <= {0, 1}:
            mapping = {0: "Negative", 1: "Positive"}
            return numeric.map(mapping)
        if values <= {-1, 0, 1}:
            mapping = {-1: "Negative", 0: "Neutral", 1: "Positive"}
            return numeric.map(mapping)
        if values <= {1, 2, 3, 4, 5}:
            return numeric.map(lambda v: "Negative" if v <= 2 else ("Neutral" if v == 3 else "Positive"))
        raise ValueError(f"Unknown numeric labels {sorted(values)}. Map them by hand.")

    mapped = raw_labels.astype(str).str.strip().str.lower().map(_LABEL_WORDS)
    if mapped.isna().any():
        unknown = raw_labels[mapped.isna()].unique()[:10]
        raise ValueError(f"Unknown label values {list(unknown)}. Map them by hand.")
    return mapped


if __name__ == "__main__":
    # Quick demo: python Preprocessing_pipeline.py
    samples = {
        "language": "Hello!!! Visit https://example.com 123",
        "english": "I didn't like this movie. It was NOT good!!!<br />",
        "arabic": "الخدمة كانت رائعةةة جداً وأنصح بها 👍",
    }
    print(preprocess_for_language_detection(samples["language"]))
    print(preprocess_english(samples["english"]))
    print(preprocess_arabic(samples["arabic"]))
