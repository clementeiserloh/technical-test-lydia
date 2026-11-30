"""Exact explanations for the logistic-regression branches of M3 (notebook 03).

The score of a class is intercept + sum(coef * feature). The logit gap between the predicted class and the runner-up
splits exactly into per-block contributions (coef_pred - coef_second) * x, which sum to log(p_pred / p_second).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

_NUM_BLOCKS = {"log_amount": "amount", "hour_sin": "hour", "hour_cos": "hour"}


def feature_blocks(model: Pipeline) -> np.ndarray:
    """Readable block name for every column produced by the model's ColumnTransformer."""

    def block(name: str) -> str:
        if name.startswith("text__"):
            return "merchant name"
        if name.startswith("cat__entry_method"):
            return "entry method"
        if name.startswith("cat__digitalization"):
            return "digitalization"
        num = name.removeprefix("num__")
        return _NUM_BLOCKS.get(num, num)

    return np.array([block(n) for n in model.named_steps["features"].get_feature_names_out()])


def explain_rows(model: Pipeline, features: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """For each row: the runner-up class and the top_k blocks driving the decision (positive = towards it)."""
    clf = model.named_steps["clf"]
    blocks = feature_blocks(model)
    Xt = model.named_steps["features"].transform(features).tocsr()
    proba = model.predict_proba(features)
    order = np.argsort(-proba, axis=1)
    out = []
    for i in range(len(features)):
        pred, second = order[i, 0], order[i, 1]
        row = Xt[i]
        delta = (clf.coef_[pred, row.indices] - clf.coef_[second, row.indices]) * row.data
        contrib = pd.Series(delta).groupby(blocks[row.indices]).sum()
        contrib["class prior"] = clf.intercept_[pred] - clf.intercept_[second]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top_k]
        out.append(
            {
                "runner_up": str(clf.classes_[second]),
                "top_factors": [{"factor": str(k), "contribution": round(float(v), 2)} for k, v in top.items()],
            }
        )
    return out
