"""PhishingClassifier: TF-IDF + Logistic Regression (train / predict / evaluate / save)."""
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

import config
from src.preprocessing import TextPreprocessor
from src.warnings_check import WarningChecker


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy / precision / recall / F1 (phishing = positive class) + confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


class PhishingClassifier:
    def __init__(self, threshold: float = config.THRESHOLD, remove_stopwords: bool = False):
        self.threshold = threshold
        self.preprocessor = TextPreprocessor(remove_stopwords=remove_stopwords)
        self.vectorizer = TfidfVectorizer(
            max_features=config.MAX_FEATURES,
            ngram_range=config.NGRAM_RANGE,
            min_df=config.MIN_DF,
            sublinear_tf=True,
        )
        self.model = LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED)
        self.warner = WarningChecker()
        self.is_trained = False

    # ---- training -------------------------------------------------------
    def train(self, clean_texts, labels):
        """Fit TF-IDF on the TRAINING texts only (no leakage), then fit the model."""
        X = self.vectorizer.fit_transform(clean_texts)
        self.model.fit(X, labels)
        self.is_trained = True
        return self

    def predict_proba_clean(self, clean_texts) -> np.ndarray:
        """P(phishing) for already-cleaned texts."""
        return self.model.predict_proba(self.vectorizer.transform(clean_texts))[:, 1]

    def evaluate(self, clean_texts, labels) -> dict:
        probs = self.predict_proba_clean(clean_texts)
        preds = (probs >= self.threshold).astype(int)
        return compute_metrics(labels, preds)

    # ---- single message prediction (used by the app) -------------------
    def predict(self, raw_text: str) -> dict:
        cleaned = self.preprocessor.clean(raw_text)
        if not cleaned:
            return {"label": "Unknown", "confidence": 0.0, "p_phishing": 0.0,
                    "warnings": {}, "top_words": []}
        p = float(self.predict_proba_clean([cleaned])[0])
        is_phish = p >= self.threshold
        return {
            "label": "Phishing" if is_phish else "Legitimate",
            "confidence": p if is_phish else 1 - p,
            "p_phishing": p,
            "warnings": self.warner.check(raw_text),
            "top_words": self.explain(cleaned),
        }

    # ---- interpretability ----------------------------------------------
    def _weights(self):
        return dict(zip(self.vectorizer.get_feature_names_out(), self.model.coef_[0]))

    def top_words(self, n: int = 15):
        """Words with the biggest positive (phishing) / negative (legitimate) weights."""
        names = self.vectorizer.get_feature_names_out()
        coef = self.model.coef_[0]
        order = np.argsort(coef)
        phish = [(names[i], float(coef[i])) for i in order[::-1][:n]]
        legit = [(names[i], float(coef[i])) for i in order[:n]]
        return phish, legit

    def explain(self, clean_text: str, n: int = 5):
        """Words in THIS message that pushed hardest towards phishing."""
        weights = self._weights()
        vec = self.vectorizer.transform([clean_text])
        names = self.vectorizer.get_feature_names_out()
        contrib = [(names[i], float(vec[0, i] * weights[names[i]])) for i in vec.nonzero()[1]]
        contrib.sort(key=lambda x: x[1], reverse=True)
        return [(w, c) for w, c in contrib[:n] if c > 0]

    # ---- saving ---------------------------------------------------------
    def save(self, path=config.MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=config.MODEL_PATH) -> "PhishingClassifier":
        return joblib.load(path)
