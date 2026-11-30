"""Builds notebooks/02_modeling.ipynb. Usage: python build_model.py <output_path>"""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 — Modeling: baselines and first iterations

Builds on the decisions from `01_exploration.ipynb`:

- **Deduplicate on `ref_id`** before any split.
- **`refund` is a rule** (`amount > 0`). The model only learns the 11 spending classes.
- **Predict `minor_category` only**. `major_category` is derived from the deterministic mapping (`refund` → `null`).
- **No PII features** (`member_id`, `member_name`), no identifiers, no constant columns, no `fees`.

Iterations: **B0** majority → **B1** merchant lookup → **M1** TF-IDF char n-grams + logistic regression (text only)
→ **M2** M1 + context features. Each is evaluated under three protocols:

| Protocol | Question it answers |
|---|---|
| Stratified 5-fold CV on the train set (+ final hold-out) | How good is the model on transactions like the ones we have? |
| `GroupKFold` by merchant | How good is it on a **merchant never seen** in training? |
| Temporal split (last ~3 weeks as test) | Does it hold up on **future** transactions? |

Main metric: **macro-F1** (imbalanced classes), with accuracy and major-category accuracy.
""")

md("## 0. Setup")

code("""
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid", context="notebook")

SEED = 42
DATA_PATH = Path("..") / "transaction-dataset.csv"
""")

md("## 1. Data preparation")

code("""
raw = pd.read_csv(DATA_PATH, keep_default_na=False, dtype={"transaction_id": str, "member_id": str})
df = raw.drop_duplicates(subset="ref_id").reset_index(drop=True)
print(f"{len(raw)} rows -> {len(df)} after dedup on ref_id")

# Deterministic hierarchy, learned from data and checked to be a function (1 major per minor)
MINOR_TO_MAJOR = (df[df["minor_category"] != "refund"]
                  .groupby("minor_category")["major_category"].agg(lambda s: s.unique().tolist()))
assert MINOR_TO_MAJOR.map(len).eq(1).all()
MINOR_TO_MAJOR = MINOR_TO_MAJOR.str[0].to_dict()
MINOR_TO_MAJOR["refund"] = None
MINOR_TO_MAJOR
""")

md("""
### Feature engineering

Everything below is a **pure function of a single transaction**, so it can be reused unchanged by the API later
(no statistics computed across rows here; those are learned inside the sklearn pipeline).
""")

code("""
def normalize_title(title: str) -> str:
    \"\"\"Text used by the TF-IDF: uppercase, digit runs -> '0', punctuation -> space.\"\"\"
    s = title.upper()
    s = re.sub(r"\\d+", " 0 ", s)
    s = re.sub(r"[^A-Z0 ]", " ", s)
    return re.sub(r"\\s+", " ", s).strip()


def merchant_key(title: str) -> str:
    \"\"\"Coarse merchant identity (letters only), used for the lookup baseline and for grouping.\"\"\"
    return re.sub(r"[^A-Z]", "", title.upper())


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    abs_amount = d["amount_value"].abs()
    hour = pd.to_datetime(d["created_at"], utc=True).dt.hour
    return pd.DataFrame({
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
    }, index=d.index)


X_all = build_features(df)
X_all.head()
""")

code("""
# refund rule, checked on the whole dataset
is_refund_rule = df["amount_value"] > 0
print("refund rule vs label:")
print(pd.crosstab(is_refund_rule, df["minor_category"] == "refund", rownames=["amount > 0"], colnames=["is refund"]))

spend = ~is_refund_rule
X, y = X_all[spend], df.loc[spend, "minor_category"]
print(f"\\nspending transactions for the model: {len(X)}, classes: {y.nunique()}")
""")

md("""
### Hold-out split

20% stratified hold-out, **kept aside until the final evaluation** (section 5). All model selection is done with
cross-validation on the remaining 80%.
""")

code("""
idx_train, idx_test = train_test_split(X.index, test_size=0.2, stratify=y, random_state=SEED)
X_train, y_train, X_test, y_test = X.loc[idx_train], y.loc[idx_train], X.loc[idx_test], y.loc[idx_test]
print(f"train={len(X_train)}  test={len(X_test)}")
""")

md("## 2. Models")

code("""
class MerchantLookup(BaseEstimator, ClassifierMixin):
    \"\"\"B1: majority label per merchant_key seen in training; global majority otherwise.\"\"\"

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.table_ = y.groupby(X["merchant_key"]).agg(lambda s: s.mode().iloc[0]).to_dict()
        self.default_ = y.mode().iloc[0]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return X["merchant_key"].map(self.table_).fillna(self.default_).to_numpy()


TEXT_VECTORIZER = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
CONTEXT_CAT = ["entry_method", "digitalization"]
CONTEXT_NUM = ["is_monthly", "log_amount", "is_round", "hour_sin", "hour_cos"]


def make_lr(context: bool = True, card_name: bool = False, C: float = 10.0, class_weight="balanced"):
    transformers = [("text", TfidfVectorizer(**TEXT_VECTORIZER), "text")]
    if context:
        transformers += [
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), CONTEXT_CAT),
            ("num", StandardScaler(), CONTEXT_NUM),
        ]
    if card_name:
        transformers += [("card", OneHotEncoder(handle_unknown="ignore"), ["card_name"])]
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000)),
    ])


MODELS = {
    "B0 majority": DummyClassifier(strategy="most_frequent"),
    "B1 merchant lookup": MerchantLookup(),
    "M1 text LR": make_lr(context=False),
    "M2 text+context LR": make_lr(context=True),
}
""")

md("""
### Evaluation helpers

Beyond the global metrics, every protocol reports accuracy separately on **seen** and **unseen** merchants
(`merchant_key` present or not in the training fold).
""")

code("""
def scores(y_true, y_pred, seen=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    major = lambda a: np.array([MINOR_TO_MAJOR[c] for c in a])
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


def cross_validate(models: dict, X, y, splitter, groups=None) -> pd.DataFrame:
    rows = []
    for fold, (tr, te) in enumerate(splitter.split(X, y, groups)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        seen = Xte["merchant_key"].isin(set(Xtr["merchant_key"]))
        for name, model in models.items():
            pred = clone(model).fit(Xtr, ytr).predict(Xte)
            rows.append({"model": name, "fold": fold, **scores(yte, pred, seen)})
    res = pd.DataFrame(rows).drop(columns="fold").groupby("model", sort=False)
    return res.mean().round(3).join(res["macro_f1"].std().round(3).rename("macro_f1_std"))
""")

md("## 3. Baselines and first iterations")
md("### 3.1 Stratified 5-fold CV (train set)")

code("""
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_strat = cross_validate(MODELS, X_train, y_train, skf)
cv_strat
""")

md("### 3.2 New merchants: `GroupKFold` by merchant (train set)")

code("""
gkf = GroupKFold(n_splits=5)
cv_group = cross_validate(MODELS, X_train, y_train, gkf, groups=X_train["merchant_key"])
cv_group
""")

md("### 3.3 Temporal split (whole spending set)")

code("""
created = pd.to_datetime(df.loc[X.index, "created_at"], utc=True)
cutoff = created.max() - pd.Timedelta(weeks=3)
is_future = (created > cutoff).to_numpy()
print(f"cutoff {cutoff:%Y-%m-%d}: train={(~is_future).sum()}  test={is_future.sum()}")


class TimeSplit:
    def split(self, X, y=None, groups=None):
        yield np.where(~is_future)[0], np.where(is_future)[0]


cv_time = cross_validate(MODELS, X, y, TimeSplit())
cv_time
""")

md("""
**→ Takeaway**
- **B1 (lookup) is a strong baseline on known merchants**: 0.955 accuracy on seen merchants, close to the ~96%
  noise ceiling. But it is useless on new merchants (falls back to the majority class).
- **M1 (text only)** beats B1 overall (+3.6 points of macro-F1 in stratified CV) thanks to spelling variants, and
  reaches 0.74 on new merchants instead of 0.30.
- **M2 (text + context)** is slightly *below* M1 on known merchants (−0.6 points, within one std). It is clearly
  better on **new merchants**: 0.815 accuracy and 0.663 macro-F1, vs 0.737 and 0.515. The amount and the entry
  method compensate for an uninformative name.
- **Temporal split**: same ranking and slightly higher scores than the random split, so there is no visible
  drift over the 3 months.
- The **new-merchant** protocol is the hardest and the most variable (macro-F1 std ≈ 0.10 across folds). That is
  where the remaining effort should go.
""")

md("## 4. Iterating on M2")
md("""
### 4.1 Regularization strength `C` and class weighting

Evaluated on **both** stratified and merchant-grouped CV. The selection criterion is the **mean macro-F1 of the two
protocols**, because a configuration that only wins on known merchants is not what we want in production.
""")

code("""
grid = {}
for cw in ["balanced", None]:
    for C in [1, 3, 10, 30]:
        grid[f"M2 C={C} cw={cw}"] = make_lr(C=C, class_weight=cw)

cv_grid = pd.concat({
    "stratified": cross_validate(grid, X_train, y_train, skf)[["accuracy", "macro_f1"]],
    "new merchant": cross_validate(grid, X_train, y_train, gkf, groups=X_train["merchant_key"])[["accuracy", "macro_f1"]],
}, axis=1)
cv_grid[("selection_score", "")] = cv_grid.xs("macro_f1", axis=1, level=1).mean(axis=1).round(3)
cv_grid.sort_values(("selection_score", ""), ascending=False)
""")

md("""
**→ Takeaway**
- `C` matters little between 3 and 30. `C=1` under-fits and loses on new merchants.
- **Class weighting is a trade-off.** Without it, the model gains about 2 points of macro-F1 on known merchants
  (0.917 vs 0.899). With `balanced`, it gains a bit of macro-F1 on new merchants (0.663 vs 0.649) but loses accuracy
  there. The selection score is a tie (0.783 vs 0.781), and the selected configuration is `C=10, no class_weight`.
  With ~4% label noise, up-weighting rare classes also up-weights their noisy labels, which can explain why
  `balanced` doesn't help on known merchants.
""")

md("### 4.2 Ablations: which context features matter? (stratified + group CV)")

code("""
def make_ablation(drop_cat=(), drop_num=(), card_name=False, C=10):
    global CONTEXT_CAT, CONTEXT_NUM
    saved = CONTEXT_CAT, CONTEXT_NUM
    CONTEXT_CAT = [c for c in saved[0] if c not in drop_cat]
    CONTEXT_NUM = [c for c in saved[1] if c not in drop_num]
    try:
        return make_lr(context=True, card_name=card_name, C=C)
    finally:
        CONTEXT_CAT, CONTEXT_NUM = saved


ablations = {
    "M2 full": make_ablation(),
    "+ card_name": make_ablation(card_name=True),
    "- entry_method": make_ablation(drop_cat=["entry_method"]),
    "- digitalization": make_ablation(drop_cat=["digitalization"]),
    "- amount (log, round)": make_ablation(drop_num=["log_amount", "is_round"]),
    "- hour": make_ablation(drop_num=["hour_sin", "hour_cos"]),
    "- is_monthly": make_ablation(drop_num=["is_monthly"]),
}
abl = pd.concat({
    "stratified": cross_validate(ablations, X_train, y_train, skf)[["accuracy", "macro_f1"]],
    "new merchant": cross_validate(ablations, X_train, y_train, gkf, groups=X_train["merchant_key"])[["accuracy", "macro_f1"]],
}, axis=1)
abl
""")

md("""
**→ Takeaway** (ablations run on M2 with `C=10, balanced`; we compare deltas, not absolute values)
- **`card_name` hurts** on both protocols (−1.4 / −3.2 points of macro-F1). This confirms the EDA intuition: the card
  describes the customer, not the purchase. Dropped for good.
- **Amount** (−6.8 points) and **entry method** (−3.6 points) are the most useful context features **for new
  merchants**. On known merchants they barely matter, because the name already says it all.
- `digitalization`, `hour` and `is_monthly` are neutral within noise (fold std ≈ 0.10 on the grouped protocol).
  We keep them for now, as they are cheap. They are candidates for removal in a simpler final model.
""")

md("## 5. Final evaluation on the hold-out (selected model)")

code("""
best_name = cv_grid["selection_score"].idxmax()
print("selected config:", best_name)
final_model = grid[best_name].fit(X_train, y_train)
pred_test = final_model.predict(X_test)
seen_test = X_test["merchant_key"].isin(set(X_train["merchant_key"]))

lookup = MerchantLookup().fit(X_train, y_train)
holdout = pd.DataFrame({
    "B1 merchant lookup": scores(y_test, lookup.predict(X_test), seen_test),
    best_name: scores(y_test, pred_test, seen_test),
}).T.round(3)
holdout
""")

code("""
print(classification_report(y_test, pred_test, digits=3))
""")

md("### Full system (refund rule + model) on the hold-out")

code("""
def predict_system(raw_rows: pd.DataFrame, model) -> pd.DataFrame:
    \"\"\"End-to-end prediction as the API will do it: refund rule, then model, then minor->major mapping.\"\"\"
    feats = build_features(raw_rows)
    minor = pd.Series("refund", index=raw_rows.index, dtype=object)
    spend_mask = raw_rows["amount_value"] <= 0
    if spend_mask.any():
        minor[spend_mask] = model.predict(feats[spend_mask])
    return pd.DataFrame({"minor_category": minor, "major_category": minor.map(MINOR_TO_MAJOR)})


refund_idx = df.index[is_refund_rule]
_, refund_test = train_test_split(refund_idx, test_size=0.2, random_state=SEED)
sys_rows = df.loc[list(idx_test) + list(refund_test)]
sys_pred = predict_system(sys_rows, final_model)
print(f"{len(sys_rows)} transactions ({len(refund_test)} refunds)")
print(f"minor accuracy: {accuracy_score(sys_rows['minor_category'], sys_pred['minor_category']):.3f}")
print(f"major accuracy: {(sys_rows['major_category'].replace('', None).fillna('∅') == sys_pred['major_category'].fillna('∅')).mean():.3f}")
""")

md("## 6. Error analysis")

code("""
labels = sorted(y.unique())
cm = confusion_matrix(y_test, pred_test, labels=labels)
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(pd.DataFrame(cm, labels, labels), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            mask=cm == 0)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title("Hold-out confusion matrix (zeros hidden)")
plt.show()
""")

code("""
err = X_test.assign(true=y_test, pred=pred_test, title=df.loc[X_test.index, "title"])
err = err[err["true"] != err["pred"]]

# Is the prediction the merchant's majority label in training? If yes, the "error" is most likely label noise.
train_majority = y_train.groupby(X_train["merchant_key"]).agg(lambda s: s.mode().iloc[0])
err["merchant_majority"] = err["merchant_key"].map(train_majority)
err["kind"] = np.select(
    [err["merchant_majority"].isna(), err["pred"] == err["merchant_majority"]],
    ["unseen merchant", "pred = merchant majority (likely label noise)"],
    "real model error (seen merchant)",
)
print(f"{len(err)} errors on {len(X_test)} hold-out transactions")
err["kind"].value_counts().to_frame("n")
""")

code("""
(err.groupby(["true", "pred"]).size().sort_values(ascending=False).head(12).to_frame("n"))
""")

code("""
err.loc[err["kind"] != "pred = merchant majority (likely label noise)",
        ["title", "true", "pred", "kind"]].head(25)
""")

md("### Confidence: coverage vs accuracy")

code("""
proba = final_model.predict_proba(X_test)
conf = proba.max(axis=1)
correct = (pred_test == y_test.to_numpy())
order = np.argsort(-conf)
coverage = np.arange(1, len(conf) + 1) / len(conf)
acc_at_cov = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(coverage, acc_at_cov)
ax.set_xlabel("coverage (share of transactions auto-labeled, most confident first)")
ax.set_ylabel("accuracy on covered")
ax.set_title("Coverage / accuracy trade-off")
plt.show()

for t in [0.5, 0.7, 0.9]:
    m = conf >= t
    print(f"threshold {t}: coverage={m.mean():.1%}  accuracy={correct[m].mean():.3f}  (rest -> 'to review')")
""")

md("""
**→ Takeaway (error analysis)**
- About **3/4 of the hold-out errors are most likely label noise**: the model predicts the merchant's usual label
  and the row carries a neighbour label (restaurants ↔ supermarkets, betting ↔ multimedia…). Those errors are
  expected and cannot be fixed by the model. Measured against "plausible" labels, the model would be around 98–99%.
- Most of the remaining errors concern **unseen merchants** whose name is ambiguous or generic (`LA COMMUNE`,
  `BENE BONO`, `FACILITY PARK`). Some would be easy for a human with domain knowledge (`PHIE` = pharmacie,
  `TRATTORIA`, `SUSHI`).
- A few **real errors on known merchants** show the context features overriding a clear name (e.g. a hairdresser
  predicted `atm`, a betting site predicted `restaurants`). It is worth investigating whether a feature is
  over-weighted.
- **Confidence barely helps**: at threshold 0.9 we keep 82% of transactions for only +1.7 points of accuracy. That
  is consistent with noise-dominated errors, where the model is confidently "wrong" on mislabeled rows. Thresholding
  is still useful in production to flag unseen and ambiguous merchants.
""")

md("""
## 7. What does the model actually learn?

A merchant lookup table (B1) already does ~95% on known merchants. So what does the ML model add? This section
looks inside M1 (text only) and the selected M2 (text + context), both trained on the train set.
""")

md("### 7.1 Same title → same prediction?")

code("""
m1_final = make_lr(context=False, C=10, class_weight=None).fit(X_train, y_train)
titles_train = df.loc[X_train.index, "title"]

for name, model in [("M1 text only", m1_final), (f"{best_name}", final_model)]:
    n_pred = pd.Series(model.predict(X_train), index=X_train.index).groupby(titles_train).nunique()
    print(f"{name:18s}: {(n_pred > 1).sum()} / {len(n_pred)} titles get more than one distinct prediction")

p = pd.Series(final_model.predict(X_train), index=X_train.index)
multi = p.groupby(titles_train).nunique().loc[lambda s: s > 1].index
(df.loc[X_train.index].assign(pred=p)[lambda d: d["title"].isin(multi)]
   .groupby(["title", "pred"])
   .agg(n=("pred", "size"), median_amount=("amount_value", "median"),
        entry_method=("merchant_pan_entry_method", lambda s: s.mode().iloc[0])))
""")

md("### 7.2 What M1 learned: the most weighted character n-grams per class")

code("""
vec = m1_final.named_steps["features"].named_transformers_["text"]
vocab = vec.get_feature_names_out()
coefs = m1_final.named_steps["clf"].coef_
pd.DataFrame({
    cls: [repr(g) for g in vocab[np.argsort(-coefs[i])[:8]]]
    for i, cls in enumerate(m1_final.classes_)
}).T.rename(columns=lambda i: f"#{i + 1}")
""")

md("### 7.3 Generalization: invented merchant names, never seen in the data")

code("""
BASE_TXN = dict(amount_value=-15.0, created_at="2026-06-01T13:00:00Z", merchant_pan_entry_method="CHIP_CONTACTLESS",
                digitalization_type="apple_pay", pfm_recurring_frequency="", card_name="Carte standard")

invented = ["PHARMACIE DES TILLEULS", "PHIE DES LILAS", "PIZZERIA DA MARIO", "SUSHI SHOP NANTES", "COIFFURE ELODIE",
            "SHELL STATION A6", "CARREFOUR EXPRESS LYON", "SPOTIFY PREMIUM", "UNIBET FR", "SNCF CONNECT",
            "BOULANGERIE PAUL", "ZZQX TRADING"]
rows = pd.DataFrame([{**BASE_TXN, "title": t} for t in invented])
assert not rows["title"].map(merchant_key).isin(set(X["merchant_key"])).any(), "an invented name exists in the data"

proba = m1_final.predict_proba(build_features(rows))
top = np.argsort(-proba, axis=1)
pd.DataFrame({
    "title": invented,
    "prediction": m1_final.classes_[top[:, 0]],
    "confidence": proba[np.arange(len(rows)), top[:, 0]].round(2),
    "2nd choice": [f"{m1_final.classes_[j]} ({proba[i, j]:.2f})" for i, j in enumerate(top[:, 1])],
})
""")

md("### 7.4 Same name, different context (M2)")

code("""
CONTEXTS = {
    "-15 € contactless, 13h": {},
    "-40 € chip inserted (round)": dict(amount_value=-40.0, merchant_pan_entry_method="CHIP", digitalization_type="none"),
    "-7.99 € card on file, monthly, 3h": dict(amount_value=-7.99, merchant_pan_entry_method="CARD_ON_FILE",
                                              pfm_recurring_frequency="monthly", digitalization_type="none",
                                              created_at="2026-06-01T03:00:00Z"),
}
out = {}
for title in ["CARREFOUR CITY", "CAMILLE ALBANE", "LA COMMUNE", "ZZQX TRADING"]:
    out[title] = {}
    for ctx_name, ctx in CONTEXTS.items():
        pr = final_model.predict_proba(build_features(pd.DataFrame([{**BASE_TXN, **ctx, "title": title}])))[0]
        out[title][ctx_name] = f"{final_model.classes_[pr.argmax()]} ({pr.max():.2f})"
pd.DataFrame(out).T
""")

md("""
**→ Takeaway**
- **M1 is a deterministic function of the name.** The same title always gets the same prediction. M2 almost too:
  only 4 titles out of 878 get two different predictions, when the context differs (amount, entry method).
- **The model does not memorize names, it learns weights on pieces of names.** `pha` / ` ph` → pharmacies,
  `bet` / `pmu` → betting, `barb` → hairdresser, `uber` → transport, `dac` (Total *Dac* stations) → gas stations.
  Some n-grams are generic (`' le '`, `' 0'`) and reflect the dataset's merchants more than a real rule.
- **That is what the ML adds over a lookup table: generalization to names never seen.** Invented names are mostly
  classified correctly (pharmacie, phie, pizzeria, coiffure, Shell, Spotify, SNCF). When the name carries no known
  pattern (`BOULANGERIE` is absent from the data, `ZZQX TRADING` is gibberish), the model still answers, but with
  **low confidence (0.35–0.58)**. That is the signal to use for a "to review" status.
- **Limit: context can override a clear name.** With "chip inserted + round amount", M2 predicts `atm` even for
  `CARREFOUR CITY` (0.73) or a hairdresser. The context features are useful for ambiguous names (sections 3–4) but
  over-weighted for unambiguous ones. **Next fix to try**: keep text and context in separate models and let the
  context only arbitrate when the text model is unsure, or add text × context interactions (gradient boosting).
""")

md("""
## 8. Explainability

M2 is a multinomial logistic regression, so explanations are **exact**: the score of class *k* is
`intercept_k + Σ_j coef_kj · x_j`. To explain *"why class A rather than class B"*, we decompose the **logit gap**
`score_A − score_B` into contributions `(coef_Aj − coef_Bj) · x_j`. The contributions sum exactly to the gap, with
no approximation (SHAP would give the same thing for a linear model).

The thousands of features are grouped into readable **blocks**:
- `text`: all the character n-grams of the name;
- `entry_method`, `digitalization`: their one-hot columns;
- `amount`: `log_amount`;
- `is_round`, `is_monthly`;
- `hour`: sin + cos.

Numeric features are standardized, so their contributions read **relative to the average transaction**.
""")

code("""
def feature_blocks(model) -> pd.Series:
    \"\"\"Map every column produced by the ColumnTransformer to a readable block name.\"\"\"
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


BLOCKS = feature_blocks(final_model)
BLOCK_ORDER = list(dict.fromkeys(BLOCKS))
print(BLOCKS.value_counts().to_string())
""")

code("""
def block_logits(model, feats: pd.DataFrame) -> dict:
    \"\"\"Per-block contribution to every class score: {block: array (n_rows, n_classes)}.\"\"\"
    Xt = model.named_steps["features"].transform(feats)
    W = model.named_steps["clf"].coef_
    out = {}
    for b in BLOCK_ORDER:
        cols = np.where(BLOCKS.to_numpy() == b)[0]
        out[b] = np.asarray(Xt[:, cols] @ W[:, cols].T)
    return out


def explain(raw_rows: pd.DataFrame, model=None, top_ngrams: int = 4) -> pd.DataFrame:
    \"\"\"For each transaction: predicted class vs runner-up, and the contribution of each block to the logit gap.

    Positive = pushes towards the prediction, negative = pushes towards the runner-up.
    \"\"\"
    model = model or final_model
    clf = model.named_steps["clf"]
    feats = build_features(raw_rows)
    proba = model.predict_proba(feats)
    order = np.argsort(-proba, axis=1)
    pred, second = order[:, 0], order[:, 1]
    rows_idx = np.arange(len(feats))

    contrib = block_logits(model, feats)
    res = pd.DataFrame({
        "title": raw_rows["title"].to_numpy(),
        "prediction": clf.classes_[pred],
        "p": proba[rows_idx, pred].round(2),
        "vs runner-up": clf.classes_[second],
        "p2": proba[rows_idx, second].round(2),
    })
    for b in BLOCK_ORDER:
        res[b] = (contrib[b][rows_idx, pred] - contrib[b][rows_idx, second]).round(2)
    res["intercept"] = (clf.intercept_[pred] - clf.intercept_[second]).round(2)

    # which n-grams drive the text block (towards the prediction, or against it)
    Xt = model.named_steps["features"].transform(feats).tocsr()
    text_cols = np.where(BLOCKS.to_numpy() == "text")[0]
    vocab = model.named_steps["features"].get_feature_names_out()
    drivers = []
    for i in rows_idx:
        row = Xt[i, text_cols]
        cols = text_cols[row.indices]
        delta = (clf.coef_[pred[i], cols] - clf.coef_[second[i], cols]) * row.data
        top = np.argsort(-np.abs(delta))[:top_ngrams]
        drivers.append(", ".join(f"{vocab[cols[j]].removeprefix('text__')!r}{delta[j]:+.2f}" for j in top))
    res["text drivers"] = drivers
    return res
""")

md("### 8.1 Local explanations: the problematic cases")

code("""
cases = pd.DataFrame([
    {**BASE_TXN, "title": "CARREFOUR CITY"},
    {**BASE_TXN, **CONTEXTS["-40 € chip inserted (round)"], "title": "CARREFOUR CITY"},
    {**BASE_TXN, "title": "CAMILLE ALBANE"},
    {**BASE_TXN, **CONTEXTS["-40 € chip inserted (round)"], "title": "CAMILLE ALBANE"},
    {**BASE_TXN, **CONTEXTS["-40 € chip inserted (round)"], "title": "RETRAIT DAB"},
    {**BASE_TXN, "title": "BOULANGERIE PAUL"},
])
cases.insert(0, "context", ["contactless -15", "chip -40 round", "contactless -15", "chip -40 round",
                            "chip -40 round", "contactless -15"])
expl_cases = explain(cases)
expl_cases.insert(1, "context", cases["context"])
expl_cases
""")

md("""
How to read a row: the numbers are logit points. The sum of the block columns plus `intercept` equals
`log(p / p2)`, the gap between the prediction and the runner-up.
""")

code("""
# sanity check: the decomposition is exact (computed on unrounded values)
feats_cases = build_features(cases)
proba_cases = final_model.predict_proba(feats_cases)
srt = np.sort(proba_cases, axis=1)
gap = np.log(srt[:, -1] / srt[:, -2])
contrib = block_logits(final_model, feats_cases)
clf = final_model.named_steps["clf"]
o = np.argsort(-proba_cases, axis=1)
r = np.arange(len(cases))
recomposed = sum(contrib[b][r, o[:, 0]] - contrib[b][r, o[:, 1]] for b in BLOCK_ORDER) \\
    + clf.intercept_[o[:, 0]] - clf.intercept_[o[:, 1]]
print("max |log(p/p2) - sum of contributions| =", np.abs(gap - recomposed).max())
""")

md("### 8.2 Hold-out errors explained")

code("""
err_rows = df.loc[err.index]
expl_err = explain(err_rows).assign(true=err["true"].to_numpy(), kind=err["kind"].to_numpy())
cols = ["title", "true", "prediction", "p", "vs runner-up", "kind"] + BLOCK_ORDER + ["intercept", "text drivers"]
expl_err.loc[expl_err["kind"] != "pred = merchant majority (likely label noise)", cols].head(15)
""")

md("### 8.3 Global view: which blocks drive the decisions?")

code("""
expl_test = explain(df.loc[X_test.index], top_ngrams=0)
expl_test["correct"] = expl_test["prediction"].to_numpy() == y_test.to_numpy()
expl_test["seen"] = seen_test.to_numpy()

abs_c = expl_test[BLOCK_ORDER].abs()
share = abs_c.div(abs_c.sum(axis=1), axis=0)
summary = pd.DataFrame({
    "all": share.mean(),
    "seen merchants": share[expl_test["seen"]].mean(),
    "unseen merchants": share[~expl_test["seen"]].mean(),
}).round(3)
ax = summary.T.plot.barh(stacked=True, figsize=(10, 3), colormap="tab10")
ax.set_xlabel("average share of |contribution| to the decision (pred vs runner-up)")
ax.legend(bbox_to_anchor=(1, 1))
plt.show()
summary
""")

code("""
# Decisions taken AGAINST the text: the text favours the runner-up, but the prediction wins anyway.
# Who wins against the text: the context blocks or the class prior (intercept)?
ctx_blocks = [b for b in BLOCK_ORDER if b != "text"]
expl_test["context"] = expl_test[ctx_blocks].sum(axis=1)
against_text = expl_test["text"] < 0
expl_test["winner vs text"] = np.where(expl_test["context"] >= expl_test["intercept"], "context", "class prior")

print(f"decisions taken against the text: {against_text.mean():.1%} of the hold-out ({against_text.sum()} transactions)")
print(f"  accuracy in those decisions: {expl_test.loc[against_text, 'correct'].mean():.3f}"
      f"   vs {expl_test.loc[~against_text, 'correct'].mean():.3f} otherwise")
print(f"  share on unseen merchants : {(~expl_test.loc[against_text, 'seen']).mean():.0%}"
      f"   (vs {(~expl_test['seen']).mean():.0%} in the whole hold-out)")
print()
print(expl_test[against_text].groupby("winner vs text")["correct"].agg(n="size", accuracy="mean").round(3))
print("\\nmain context block when the context wins:")
ctx_wins = against_text & (expl_test["winner vs text"] == "context")
print(expl_test.loc[ctx_wins, ctx_blocks].idxmax(axis=1).value_counts().to_string())
""")

code("""
expl_test.loc[against_text, ["title", "prediction", "p", "vs runner-up", "correct", "seen", "winner vs text", "text"]
              + ctx_blocks + ["intercept"]].sort_values("correct").head(12)
""")

md("### 8.4 The `is_round` coefficient")

code("""
clf = final_model.named_steps["clf"]
col = np.where(BLOCKS.to_numpy() == "is_round")[0][0]
coef_round = pd.Series(clf.coef_[:, col], index=clf.classes_).sort_values()
print("coefficient of is_round (standardized) per class:")
print(coef_round.round(2).to_string())
print()
print("share of round amounts per class in the training data:")
abs_amt = df.loc[X_train.index, "amount_value"].abs()
print(((abs_amt % 10 == 0) & (abs_amt > 0)).groupby(y_train).mean().map("{:.1%}".format).to_string())
""")

md("""
**→ Takeaway**
- **The decomposition is exact** (error ~1e-15). Every prediction can be explained as "text +x, entry method +y,
  class prior +z…" at no extra cost, which is ready to expose in the API (`explain=true`).
- **The text drives the decisions**: 63% of the decision weight on average. Entry method (13%) and digitalization
  (10%) come next, then is_round (6%). The amount itself weighs little (2%).
- **Decisions taken against the text are rare** (1.8% of the hold-out) and concentrated on unseen merchants (36%
  of them, vs 5% overall). Two different mechanisms:
  - **The context wins** (19 cases): correct **84%** of the time. This is the intended behaviour, where the context
    helps ambiguous names, so it should be kept.
  - **The class prior wins** (9 cases): correct only **44%** of the time. When the text is weak, the intercept
    pushes towards the big classes (supermarkets, restaurants). Example: `PHIE VACHE NOIRE`, where the text votes
    pharmacies (−2.64) but the prior votes supermarkets (+2.54). This is the price of `class_weight=None`. All these
    errors have p < 0.5, so a **confidence threshold of 0.5 would catch them**.
- **Root cause of the "→ atm" cases: `is_round`.** ATM amounts are 98% round versus ≈0% for most classes. The
  model therefore gives this single feature a huge weight: up to **+8 logits** for atm vs supermarkets, far more
  than a clear name (−5). Combined with `CHIP` (+1.6 to +2.6), it overrides `CARREFOUR CITY` or the hairdresser
  `CAMILLE ALBANE`. It is rare in the hold-out (1 real error), but structurally risky in production: hairdressers
  (7% round) or a fuel fill-up of exactly 50 € paid by inserted card would be sent to atm.
  **Fix to try**: let `is_round` act only through an interaction with the text (trees, or text-conditional
  features), or cap its weight. Then check the effect on ATM recall.
""")

md("""
## Summary

| | Stratified CV (macro-F1) | New merchants (macro-F1) | Hold-out accuracy | Hold-out macro-F1 |
|---|---|---|---|---|
| B0 majority | 0.042 | 0.040 | — | — |
| B1 merchant lookup | 0.869 | 0.040 | 0.913 | 0.874 |
| M1 text LR | 0.905 | 0.515 | — | — |
| **M2 text + context LR (C=10)** | **0.917** | **0.649** | **0.935** | **0.910** |

- **Full system** on the hold-out (refund rule + M2 + mapping): **0.936** minor accuracy, **0.948** major accuracy.
- The ceiling is around 96% because of label noise, and about 3/4 of the remaining errors are label noise.
- The real margin for progress is on **new merchants** (0.83 accuracy, 0.65 macro-F1).

**Next iterations**
1. **New merchants**: word-level n-grams in addition to char n-grams, a small keyword dictionary for domain
   prefixes (`PHIE`, `PHARMA`, `BOULANG`, `RESTO`…), or a gradient-boosting model on [TF-IDF SVD + context] to
   capture interactions (e.g. `CHIP` + round amount + bank name).
2. **Fix the over-weighted `is_round`** identified in section 8 (up to +8 logits towards atm): interactions or
   trees, then check ATM recall and the "chip + round amount" cases.
3. **Class prior vs `class_weight`**: the prior wins against a weak text with 44% accuracy (section 8). Try
   intermediate class weights, or rely on a "to review" threshold at p < 0.5.
4. **Label noise**: detect suspicious labels from out-of-fold predictions, retrain without them, and compare.
5. **Calibration** (`CalibratedClassifierCV`) before using the probabilities as a confidence score in the API.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "lydia-test", "display_name": "Python (lydia-test)", "language": "python"}
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
