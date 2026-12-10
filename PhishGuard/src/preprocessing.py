"""Text cleaning used for BOTH training and prediction (so they always match)."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


class TextPreprocessor:
    """Cleans raw email text.

    Steps: lower-case -> strip HTML -> replace URLs/emails with tokens ->
    remove unwanted symbols -> collapse whitespace -> (optional) stop-words.
    """

    URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
    EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
    HTML_RE = re.compile(r"<[^>]+>")
    SYMBOL_RE = re.compile(r"[^a-z0-9\s]")
    SPACE_RE = re.compile(r"\s+")

    def __init__(self, remove_stopwords: bool = False):
        self.remove_stopwords = remove_stopwords

    def clean(self, text) -> str:
        if text is None or (isinstance(text, float) and text != text):  # None / NaN
            return ""
        text = str(text).lower()
        text = self.HTML_RE.sub(" ", text)
        text = self.URL_RE.sub(" urltoken ", text)
        text = self.EMAIL_RE.sub(" emailtoken ", text)
        text = self.SYMBOL_RE.sub(" ", text)
        text = self.SPACE_RE.sub(" ", text).strip()
        if self.remove_stopwords:
            text = " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)
        return text

    def clean_many(self, texts):
        return [self.clean(t) for t in texts]
