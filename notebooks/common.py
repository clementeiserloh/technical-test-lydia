"""Shared code for the modeling notebooks (02 to 06).

Everything a notebook needs to reproduce a previous step without re-running it: data preparation, features,
models, evaluation protocols, explainability, review policies and an on-disk cache of the expensive results.

Notebooks import it with ``from common import *``.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "transaction-dataset.csv"
CACHE_DIR = ROOT / "cache"

# ----------------------------------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------------------------------
_COMMON_HASH = hashlib.sha1(Path(__file__).read_bytes(), usedforsecurity=False).hexdigest()[:10]


def cached(name: str, fn, *key_parts):
    """Return fn() from the on-disk cache, or compute and store it.

    The cache key includes this file's content, so any change to the shared code invalidates every cached result.
    Pass in ``key_parts`` anything defined in the notebook itself that changes the result (grids, thresholds...).
    Set the environment variable ``NO_CACHE=1`` to recompute everything (final reproducibility run).
    """
    key = hashlib.sha1(repr((name, _COMMON_HASH, key_parts)).encode(), usedforsecurity=False).hexdigest()[:12]
    path = CACHE_DIR / f"{name}-{key}.joblib"
    if path.exists() and os.environ.get("NO_CACHE") != "1":
        return joblib.load(path)
    result = fn()
    CACHE_DIR.mkdir(exist_ok=True)
    joblib.dump(result, path)
    return result


def show_source(*objects) -> None:
    """Print the source of shared functions/classes, so the notebook shows the code it relies on."""
    for obj in objects:
        print(inspect.getsource(obj))


# ----------------------------------------------------------------------------------------------------------------
# Features: pure functions of a single transaction (reused unchanged by the API)
# ----------------------------------------------------------------------------------------------------------------
def normalize_title(title: str) -> str:
    """Text used by the TF-IDF: uppercase, digit runs -> '0', punctuation -> space."""
    s = title.upper()
    s = re.sub(r"\d+", " 0 ", s)
    s = re.sub(r"[^A-Z0 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def merchant_key(title: str) -> str:
    """Coarse merchant identity (letters only), used for the lookup baseline, grouping and similarity."""
    return re.sub(r"[^A-Z]", "", title.upper())


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    abs_amount = d["amount_value"].abs()
    hour = pd.to_datetime(d["created_at"], utc=True).dt.hour
    return pd.DataFrame(
        {
            "text": d["title"].map(normalize_title),
            "merchant_key": d["title"].map(merchant_key),
            "entry_method": d["merchant_pan_entry_method"],
            "digitalization": d["digitalization_type"],
            "card_name": d["card_name"],
            "is_monthly": (d["pfm_recurring_frequency"] == "monthly").astype(int),
            # clip: ~2% of amounts are implausible (up to 400k EUR); beyond 1000 EUR the value is not trusted
            "log_amount": np.log10(abs_amount.clip(upper=1000) + 1),
            "is_round": ((abs_amount % 10 == 0) & (abs_amount > 0)).astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=d.index,
    )


# ----------------------------------------------------------------------------------------------------------------
# Data preparation and splits
# ----------------------------------------------------------------------------------------------------------------
def prepare_data() -> SimpleNamespace:
    """Load, deduplicate, apply the refund rule, build features and the fixed hold-out split.

    - dedup on ref_id (120 exact duplicates, notebook 01)
    - refund <=> amount > 0: deterministic rule, the model only learns the 11 spending classes
    - 20% stratified hold-out, kept aside for final evaluations; model selection uses CV on the train part
    """
    raw = pd.read_csv(DATA_PATH, keep_default_na=False, dtype={"transaction_id": str, "member_id": str})
    df = raw.drop_duplicates(subset="ref_id").reset_index(drop=True)

    minor_to_major = (
        df[df["minor_category"] != "refund"]
        .groupby("minor_category")["major_category"]
        .agg(lambda s: s.unique().tolist())
    )
    assert minor_to_major.map(len).eq(1).all(), "minor -> major must be a function"
    minor_to_major = minor_to_major.str[0].to_dict()
    minor_to_major["refund"] = None

    is_refund = df["amount_value"] > 0
    X_all = build_features(df)
    X, y = X_all[~is_refund], df.loc[~is_refund, "minor_category"]
    idx_train, idx_test = train_test_split(X.index, test_size=0.2, stratify=y, random_state=SEED)

    created = pd.to_datetime(df.loc[X.index, "created_at"], utc=True)
    cutoff = created.max() - pd.Timedelta(weeks=3)

    return SimpleNamespace(
        raw=raw,
        df=df,
        MINOR_TO_MAJOR=minor_to_major,
        is_refund=is_refund,
        X=X,
        y=y,
        X_train=X.loc[idx_train],
        y_train=y.loc[idx_train],
        X_test=X.loc[idx_test],
        y_test=y.loc[idx_test],
        seen_test=X.loc[idx_test, "merchant_key"].isin(set(X.loc[idx_train, "merchant_key"])),
        cutoff=cutoff,
        is_future=(created > cutoff).to_numpy(),
    )


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # "known merchants" protocol
gkf = GroupKFold(n_splits=5)  # "new merchants" protocol (groups=merchant_key)


class TimeSplit:
    """Single temporal split: train before the cutoff, test after (last ~3 weeks)."""

    def __init__(self, is_future):
        self.is_future = np.asarray(is_future)

    def split(self, X, y=None, groups=None):
        yield np.where(~self.is_future)[0], np.where(self.is_future)[0]


# ----------------------------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------------------------
TEXT_VECTORIZER = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
CONTEXT_CAT = ["entry_method", "digitalization"]
CONTEXT_NUM = ["is_monthly", "log_amount", "is_round", "hour_sin", "hour_cos"]

# Configurations selected in the notebooks (the selecting notebook asserts it still picks them)
M2_PARAMS = dict(C=10.0, class_weight=None)  # notebook 02, section 4.1
M3_PARAMS = dict(tau=0.6, sim=0.4)  # notebook 04, section 9.2
REVIEW_POLICY = "P4 confidence < 0.5 OR unknown merchant"  # notebook 06, section 11.3


class MerchantLookup(BaseEstimator, ClassifierMixin):
    """B1: majority label per merchant_key seen in training; global majority otherwise."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.table_ = y.groupby(X["merchant_key"]).agg(lambda s: s.mode().iloc[0]).to_dict()
        self.default_ = y.mode().iloc[0]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return X["merchant_key"].map(self.table_).fillna(self.default_).to_numpy()


def make_lr(
    context: bool = True,
    card_name: bool = False,
    C: float = 10.0,
    class_weight="balanced",
    context_cat=None,
    context_num=None,
):
    """TF-IDF char n-grams (+ optional context features) -> multinomial logistic regression.

    context=False gives M1; context=True with M2_PARAMS gives M2. context_cat / context_num allow ablations.
    """
    context_cat = CONTEXT_CAT if context_cat is None else context_cat
    context_num = CONTEXT_NUM if context_num is None else context_num
    transformers = [("text", TfidfVectorizer(**TEXT_VECTORIZER), "text")]
    if context:
        if context_cat:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), list(context_cat))
            )
        if context_num:
            transformers.append(("num", StandardScaler(), list(context_num)))
    if card_name:
        transformers.append(("card", OneHotEncoder(handle_unknown="ignore"), ["card_name"]))
    return Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000)),
        ]
    )


def make_m1():
    return make_lr(context=False, **M2_PARAMS)


def make_m2():
    return make_lr(context=True, **M2_PARAMS)


class GatedText(BaseEstimator, ClassifierMixin):
    """M3. The text-only model decides when it is confident (p >= tau) on a merchant similar to a training one
    (cosine similarity of char n-grams >= sim); otherwise the text+context model (M2) decides.
    sim=0 means 'any merchant'."""

    def __init__(self, tau=0.6, sim=0.0, C=10.0):
        self.tau, self.sim, self.C = tau, sim, C

    def fit(self, X, y):
        self.text_ = make_lr(context=False, C=self.C, class_weight=None).fit(X, y)
        self.full_ = make_lr(context=True, C=self.C, class_weight=None).fit(X, y)
        self.classes_ = self.text_.classes_
        keys = np.array(sorted(set(X["merchant_key"])))
        self.key_vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)).fit(keys)
        self.key_mat_ = self.key_vec_.transform(keys)
        return self

    def similarity(self, X):
        """Cosine similarity of each merchant_key to its nearest training merchant_key (1 = known merchant)."""
        return cosine_similarity(self.key_vec_.transform(X["merchant_key"]), self.key_mat_).max(axis=1)

    def decided_by_text(self, X):
        pt = self.text_.predict_proba(X)
        return (pt.max(axis=1) >= self.tau) & (self.similarity(X) >= self.sim - 1e-9)

    def predict_proba(self, X):
        use_text = self.decided_by_text(X)
        return np.where(use_text[:, None], self.text_.predict_proba(X), self.full_.predict_proba(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_m3():
    return GatedText(**M3_PARAMS, C=M2_PARAMS["C"])


class StackedTextContext(BaseEstimator, ClassifierMixin):
    """Gradient boosting on [out-of-fold text-model probabilities + context features] (M3 candidate)."""

    def __init__(self, C=10.0):
        self.C = C

    def _context(self, X, fit=False):
        if fit:
            self.ohe_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False).fit(
                X[CONTEXT_CAT]
            )
        return np.hstack([self.ohe_.transform(X[CONTEXT_CAT]), X[CONTEXT_NUM].to_numpy()])

    def fit(self, X, y):
        text = make_lr(context=False, C=self.C, class_weight=None)
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof = cross_val_predict(text, X, y, cv=inner, method="predict_proba")
        self.text_ = text.fit(X, y)
        self.meta_ = HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=200, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED
        )
        self.meta_.fit(np.hstack([oof, self._context(X, fit=True)]), y)
        self.classes_ = self.meta_.classes_
        return self

    def predict_proba(self, X):
        return self.meta_.predict_proba(np.hstack([self.text_.predict_proba(X), self._context(X)]))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def make_gbm(**params):
    """LightGBM on the same inputs as M2 (sparse TF-IDF + context). Imported lazily (notebook 05 only)."""
    from lightgbm import LGBMClassifier

    features = ColumnTransformer(
        [
            ("text", TfidfVectorizer(**TEXT_VECTORIZER), "text"),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CONTEXT_CAT),
            ("num", "passthrough", CONTEXT_NUM),  # trees don't need scaling
        ]
    )
    base = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        colsample_bytree=0.3,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )
    return Pipeline([("features", features), ("clf", LGBMClassifier(**{**base, **params}))])


def predict_system(raw_rows: pd.DataFrame, model, minor_to_major: dict) -> pd.DataFrame:
    """End-to-end prediction as the API will do it: refund rule, then model, then minor -> major mapping."""
    feats = build_features(raw_rows)
    minor = pd.Series("refund", index=raw_rows.index, dtype=object)
    spend_mask = raw_rows["amount_value"] <= 0
    if spend_mask.any():
        minor[spend_mask] = model.predict(feats[spend_mask])
    return pd.DataFrame({"minor_category": minor, "major_category": minor.map(minor_to_major)})


# ----------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------
def scores(y_true, y_pred, minor_to_major: dict, seen=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    major = lambda a: np.array([minor_to_major[c] for c in a])
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "major_accuracy": accuracy_score(major(y_true), major(y_pred)),
    }
    if seen is not None:
        seen = np.asarray(seen)
        out["acc_seen"] = accuracy_score(y_true[seen], y_pred[seen]) if seen.any() else np.nan
        out["acc_unseen"] = accuracy_score(y_true[~seen], y_pred[~seen]) if (~seen).any() else np.nan
        out["share_unseen"] = 1 - seen.mean()
    return out


def cross_validate(models: dict, X, y, splitter, minor_to_major: dict, groups=None) -> pd.DataFrame:
    """Mean scores per model over the folds, with accuracy on seen / unseen merchants."""
    rows = []
    for fold, (tr, te) in enumerate(splitter.split(X, y, groups)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        seen = Xte["merchant_key"].isin(set(Xtr["merchant_key"]))
        for name, model in models.items():
            pred = clone(model).fit(Xtr, ytr).predict(Xte)
            rows.append({"model": name, "fold": fold, **scores(yte, pred, minor_to_major, seen)})
    res = pd.DataFrame(rows).drop(columns="fold").groupby("model", sort=False)
    return res.mean().round(3).join(res["macro_f1"].std().round(3).rename("macro_f1_std"))


def atm_recall(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return (y_pred[y_true == "atm"] == "atm").mean()


def cross_validate_atm(models: dict, X, y, splitter, groups=None) -> pd.DataFrame:
    rows = []
    for tr, te in splitter.split(X, y, groups):
        for name, model in models.items():
            pred = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
            rows.append(
                {
                    "model": name,
                    "accuracy": accuracy_score(y.iloc[te], pred),
                    "macro_f1": f1_score(y.iloc[te], pred, average="macro"),
                    "atm_recall": atm_recall(y.iloc[te], pred),
                }
            )
    return pd.DataFrame(rows).groupby("model", sort=False).mean().round(3)


# Robustness tests (notebook 04): "inserted chip, no wallet, -40 EUR" applied to clear merchant names
BASE_TXN = dict(
    amount_value=-15.0,
    created_at="2026-06-01T13:00:00Z",
    merchant_pan_entry_method="CHIP_CONTACTLESS",
    digitalization_type="apple_pay",
    pfm_recurring_frequency="",
    card_name="Carte standard",
)
CHIP_ROUND = dict(merchant_pan_entry_method="CHIP", digitalization_type="none", amount_value=-40.0)
INVENTED_CLEAR = [
    "CARREFOUR EXPRESS LYON",
    "MONOPRIX PARIS 11",
    "AUCHAN SUPERMARCHE",
    "LECLERC DRIVE",
    "FRANPRIX REPUBLIQUE",
    "LIDL NANTES",
    "SHELL STATION A6",
    "TOTAL ACCESS",
    "ESSO EXPRESS",
    "BURGER KING GARE",
    "MC DONALDS RIVOLI",
    "PHARMACIE DES TILLEULS",
    "COIFFURE ELODIE",
    "BARBIER DU MARAIS",
    "PIZZERIA DA MARIO",
]


def robustness_sets(data) -> SimpleNamespace:
    """Stress set: hold-out transactions from known, unambiguous non-ATM merchants (label = the merchant's usual
    label in train, which excludes noisy rows), forced to CHIP_ROUND. Invented set: clear names never seen."""
    usual = data.y_train.groupby(data.X_train["merchant_key"]).agg(lambda s: s.mode().iloc[0])
    sel = (data.y_test != "atm") & (data.X_test["merchant_key"].map(usual) == data.y_test)
    assert not pd.Series(INVENTED_CLEAR).map(merchant_key).isin(set(data.X["merchant_key"])).any(), (
        "an invented name exists in the data"
    )
    return SimpleNamespace(
        stress_rows=data.df.loc[sel[sel].index].assign(**CHIP_ROUND),
        stress_true=data.y_test[sel],
        invented_rows=pd.DataFrame([{**BASE_TXN, **CHIP_ROUND, "title": t} for t in INVENTED_CLEAR]),
    )


def robustness(fitted, sets) -> dict:
    p_stress = fitted.predict(build_features(sets.stress_rows))
    p_inv = fitted.predict(build_features(sets.invented_rows))
    return {
        "stress → atm": (p_stress == "atm").mean(),
        "stress accuracy": (p_stress == sets.stress_true.to_numpy()).mean(),
        "invented → atm": (p_inv == "atm").mean(),
    }


def compare(models: dict, data, sets) -> pd.DataFrame:
    """Known-merchant CV, new-merchant CV and robustness tests side by side."""
    res = pd.concat(
        {
            "stratified": cross_validate_atm(models, data.X_train, data.y_train, skf),
            "new merchant": cross_validate_atm(
                models, data.X_train, data.y_train, gkf, groups=data.X_train["merchant_key"]
            ),
        },
        axis=1,
    )
    rob = pd.DataFrame(
        {name: robustness(clone(m).fit(data.X_train, data.y_train), sets) for name, m in models.items()}
    ).T.round(3)
    rob.columns = pd.MultiIndex.from_product([["robustness"], rob.columns])
    return res.join(rob)


def holdout_errors(data, pred_test) -> pd.DataFrame:
    """Hold-out errors, labelled as likely label noise / unseen merchant / real model error."""
    err = data.X_test.assign(true=data.y_test, pred=pred_test, title=data.df.loc[data.X_test.index, "title"])
    err = err[err["true"] != err["pred"]]
    train_majority = data.y_train.groupby(data.X_train["merchant_key"]).agg(lambda s: s.mode().iloc[0])
    err["merchant_majority"] = err["merchant_key"].map(train_majority)
    err["kind"] = np.select(
        [err["merchant_majority"].isna(), err["pred"] == err["merchant_majority"]],
        ["unseen merchant", "pred = merchant majority (likely label noise)"],
        "real model error (seen merchant)",
    )
    return err


# ----------------------------------------------------------------------------------------------------------------
# Explainability (exact for the logistic regressions, notebook 03)
# ----------------------------------------------------------------------------------------------------------------
def feature_blocks(model) -> pd.Series:
    """Map every column produced by the ColumnTransformer to a readable block name."""
    names = pd.Series(model.named_steps["features"].get_feature_names_out())

    def block(n):
        if n.startswith("text__"):
            return "text"
        if n.startswith("cat__entry_method"):
            return "entry_method"
        if n.startswith("cat__digitalization"):
            return "digitalization"
        if n.startswith("card__"):
            return "card_name"
        num = n.removeprefix("num__")
        return {"log_amount": "amount", "hour_sin": "hour", "hour_cos": "hour"}.get(num, num)

    return names.map(block)


def block_logits(model, feats: pd.DataFrame) -> dict:
    """Per-block contribution to every class score: {block: array (n_rows, n_classes)}."""
    blocks = feature_blocks(model).to_numpy()
    Xt = model.named_steps["features"].transform(feats)
    W = model.named_steps["clf"].coef_
    return {
        b: np.asarray(Xt[:, np.where(blocks == b)[0]] @ W[:, np.where(blocks == b)[0]].T) for b in dict.fromkeys(blocks)
    }


def explain(raw_rows: pd.DataFrame, model, top_ngrams: int = 4) -> pd.DataFrame:
    """For each transaction: predicted class vs runner-up, and the contribution of each block to the logit gap.

    Positive = pushes towards the prediction, negative = towards the runner-up. The block columns plus
    'intercept' sum exactly to log(p / p2).
    """
    clf = model.named_steps["clf"]
    blocks = feature_blocks(model)
    block_order = list(dict.fromkeys(blocks))
    feats = build_features(raw_rows)
    proba = model.predict_proba(feats)
    order = np.argsort(-proba, axis=1)
    pred, second = order[:, 0], order[:, 1]
    r = np.arange(len(feats))

    contrib = block_logits(model, feats)
    res = pd.DataFrame(
        {
            "title": raw_rows["title"].to_numpy(),
            "prediction": clf.classes_[pred],
            "p": proba[r, pred].round(2),
            "vs runner-up": clf.classes_[second],
            "p2": proba[r, second].round(2),
        }
    )
    for b in block_order:
        res[b] = (contrib[b][r, pred] - contrib[b][r, second]).round(2)
    res["intercept"] = (clf.intercept_[pred] - clf.intercept_[second]).round(2)

    if top_ngrams:
        Xt = model.named_steps["features"].transform(feats).tocsr()
        text_cols = np.where(blocks.to_numpy() == "text")[0]
        vocab = model.named_steps["features"].get_feature_names_out()
        drivers = []
        for i in r:
            row = Xt[i, text_cols]
            cols = text_cols[row.indices]
            delta = (clf.coef_[pred[i], cols] - clf.coef_[second[i], cols]) * row.data
            top = np.argsort(-np.abs(delta))[:top_ngrams]
            drivers.append(", ".join(f"{vocab[cols[j]].removeprefix('text__')!r}{delta[j]:+.2f}" for j in top))
        res["text drivers"] = drivers
    return res


# ----------------------------------------------------------------------------------------------------------------
# Human review (notebook 06)
# ----------------------------------------------------------------------------------------------------------------
SENSITIVE = {"betting", "pharmacies"}


def review_frame(model: GatedText, X, y) -> pd.DataFrame:
    """Everything the review policies need, for a fitted M3 and a set of transactions."""
    proba = model.predict_proba(X)
    out = pd.DataFrame(
        {
            "true": np.asarray(y),
            "pred": model.classes_[proba.argmax(axis=1)],
            "confidence": proba.max(axis=1),
            "similarity": model.similarity(X),
            "disagreement": model.text_.predict(X) != model.full_.predict(X),
        },
        index=X.index,
    )
    out["correct"] = out["true"] == out["pred"]
    return out


def oof_review_frame(data, splitter, groups=None) -> pd.DataFrame:
    """Out-of-fold M3 predictions on the train set, with everything the review policies need."""
    parts = []
    for tr, te in splitter.split(data.X_train, data.y_train, groups):
        model = make_m3().fit(data.X_train.iloc[tr], data.y_train.iloc[tr])
        parts.append(review_frame(model, data.X_train.iloc[te], data.y_train.iloc[te]))
    return pd.concat(parts)


def policies(o: pd.DataFrame) -> dict:
    """Review policies: True = send the transaction to human review."""
    low = lambda t: o["confidence"] < t
    unknown = o["similarity"] < M3_PARAMS["sim"]
    sensitive = o["pred"].isin(SENSITIVE) & (o["confidence"] < 0.8)
    return {
        "P0 no review": pd.Series(False, index=o.index),
        "P1 confidence < 0.5": low(0.5),
        "P2 confidence < 0.7": low(0.7),
        "P3 unknown merchant": unknown,
        "P4 confidence < 0.5 OR unknown merchant": low(0.5) | unknown,
        "P5 P4 OR disagreement": low(0.5) | unknown | o["disagreement"],
        "P6 P5 OR sensitive & confidence < 0.8": low(0.5) | unknown | o["disagreement"] | sensitive,
    }


def policy_table(o: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    n_err = (~o["correct"]).sum()
    for name, review in policies(o).items():
        auto = ~review
        rows[name] = {
            "% to review": review.mean() * 100,
            "auto accuracy": o.loc[auto, "correct"].mean(),
            "auto macro-F1": f1_score(o.loc[auto, "true"], o.loc[auto, "pred"], average="macro"),
            "% of errors caught": (review & ~o["correct"]).sum() / n_err * 100,
            "% of reviewed that were errors": (~o.loc[review, "correct"]).mean() * 100 if review.any() else np.nan,
        }
    return pd.DataFrame(rows).T
