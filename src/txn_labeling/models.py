"""Models: M2 (text + context logistic regression) and M3 (gated text / text + context), selected in notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from txn_labeling.features import CONTEXT_CAT, CONTEXT_NUM, MERCHANT_KEY, TEXT

TEXT_VECTORIZER = {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 2, "sublinear_tf": True}


def make_text_lr(C: float = 10.0, context: bool = True) -> Pipeline:  # noqa: N803
    """TF-IDF char n-grams of the merchant name (+ context features) -> multinomial logistic regression.

    context=False gives the text-only model (M1); context=True gives M2.
    """
    transformers: list[tuple] = [("text", TfidfVectorizer(**TEXT_VECTORIZER), TEXT)]
    if context:
        transformers += [
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CONTEXT_CAT),
            ("num", StandardScaler(), CONTEXT_NUM),
        ]
    return Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            ("clf", LogisticRegression(C=C, max_iter=3000)),
        ]
    )


class GatedTextModel(ClassifierMixin, BaseEstimator):
    """M3. The text-only model decides alone when it is confident (p >= tau) on a merchant similar to a known one
    (char n-gram cosine similarity of the merchant key >= sim); otherwise the text + context model (M2) decides.

    Why (notebooks 03-04): in M2, a round amount paid by inserted card can override an unambiguous merchant name
    (71% of known merchants sent to `atm` in a stress test). Gating on known merchants fixes it (0.4%) without
    losing the context where it matters (unknown ATM operators, ambiguous names).
    """

    def __init__(self, C: float = 10.0, tau: float = 0.6, sim: float = 0.4):  # noqa: N803
        self.C = C
        self.tau = tau
        self.sim = sim

    def fit(self, X: pd.DataFrame, y) -> GatedTextModel:
        self.text_ = make_text_lr(self.C, context=False).fit(X, y)
        self.full_ = make_text_lr(self.C, context=True).fit(X, y)
        self.classes_ = self.text_.classes_
        keys = np.array(sorted(set(X[MERCHANT_KEY])))
        self.key_vectorizer_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)).fit(keys)
        self.key_matrix_ = self.key_vectorizer_.transform(keys)
        return self

    def similarity(self, X: pd.DataFrame) -> np.ndarray:
        """Cosine similarity of each merchant key to its nearest training merchant key (1 = known merchant)."""
        return cosine_similarity(self.key_vectorizer_.transform(X[MERCHANT_KEY]), self.key_matrix_).max(axis=1)

    def decided_by_text(self, X: pd.DataFrame) -> np.ndarray:
        confident = self.text_.predict_proba(X).max(axis=1) >= self.tau
        return confident & (self.similarity(X) >= self.sim - 1e-9)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        use_text = self.decided_by_text(X)
        return np.where(use_text[:, None], self.text_.predict_proba(X), self.full_.predict_proba(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
