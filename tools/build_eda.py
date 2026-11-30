"""Builds notebooks/01_exploration.ipynb. Usage: python build_eda.py <output_path>"""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 01 — Exploratory Data Analysis: transaction labeling

**Goal.** Understand the dataset before modeling: data quality, target structure, and which signals
are available *at transaction time* to predict `minor_category` (12 classes) and `major_category` (8 classes).

Each section ends with a **→ Takeaway** that feeds a modeling decision. A summary is at the end.
""")

code("""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid", context="notebook")

DATA_PATH = Path("..") / "transaction-dataset.csv"
TARGETS = ["major_category", "minor_category"]

# keep_default_na=False: empty strings stay empty strings (e.g. no recurrence, no merchant)
df = pd.read_csv(DATA_PATH, keep_default_na=False, dtype={"transaction_id": str, "member_id": str})
df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
print(df.shape)
PII_COLS = ["member_id", "member_name"]  # direct PII: never displayed in outputs
df.drop(columns=PII_COLS).head()
""")

md("## 1. Overview: types, emptiness, cardinality")

code("""
overview = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_unique": df.nunique(),
    "n_empty": (df.astype(str).apply(lambda s: s.str.strip()) == "").sum(),
    "example": df.iloc[0].mask(df.columns.isin(PII_COLS), "<PII hidden>"),
})
overview
""")

md("""
**→ Takeaway**
- `card_type` and `amount_currency` are **constant**, so they carry no information and are dropped.
- `member_name` and `member_id` are both **direct PII**. `member_name` is the customer's name and `member_id` is a
  unique customer identifier. Neither is used as a feature (GDPR data minimisation: the model does not need them),
  and neither appears in the model, the API contract or the logs. `member_id` is used only during the
  train/test split to check for leakage between customers. Note that `member_name` is not even
  unique: there are fewer distinct names than members, because of namesakes.
- `transaction_id` and `ref_id` are identifiers, not features. `ref_id` is still useful for deduplication (section 2).
- `major_category` is empty for some rows (section 3). `merchant_name` is empty for some rows (section 5).
""")

md("## 2. Data quality")
md("### 2.1 Duplicates")

code("""
print("duplicated transaction_id:", df["transaction_id"].duplicated().sum())
print("duplicated ref_id        :", df["ref_id"].duplicated().sum())

other_cols = [c for c in df.columns if c != "transaction_id"]
print("rows identical on every column except transaction_id:", df.duplicated(subset=other_cols).sum())

dups = df[df["ref_id"].duplicated(keep=False)].sort_values("ref_id")
dups[["transaction_id", "ref_id", "created_at", "merchant_name", "amount_value", "minor_category"]].head(6)
""")

code("""
# Are duplicates concentrated in a specific transaction_id range (e.g. appended at export time)?
tid = df["transaction_id"].astype(int)
dup_mask = df.duplicated(subset=other_cols, keep="first")
print("transaction_id range, first occurrences :", tid[~dup_mask].min(), "-", tid[~dup_mask].max())
print("transaction_id range, duplicate copies  :", tid[dup_mask].min(), "-", tid[dup_mask].max())
print("duplicate copies per class:")
print(df.loc[dup_mask, "minor_category"].value_counts().to_string())
""")

md("""
**→ Takeaway:** 120 rows are **exact duplicates** with a new `transaction_id`, spread over all classes and over the
whole ID range, which looks like a double ingestion. If we keep them, one copy can land in train and the other in
test, and test scores become inflated.
**Deduplicate on `ref_id` before splitting.**
""")

md("### 2.2 Amounts: sign and outliers")

code("""
print(df["amount_value"].describe().to_string())
print()
print("positive amounts per class:")
print(df.loc[df["amount_value"] > 0, "minor_category"].value_counts().to_string())
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(np.log10(df["amount_value"].abs() + 0.01), bins=80, ax=ax)
ax.set_xlabel("log10(|amount| + 0.01)  (EUR)")
ax.set_title("Absolute amount distribution: bimodal, with a long tail of implausible values")
plt.show()

big = df[df["amount_value"].abs() > 1000]
print(f"{len(big)} transactions with |amount| > 1000 EUR ({len(big) / len(df):.1%})")
big.sort_values("amount_value")[["merchant_name", "amount_value", "merchant_pan_entry_method", "minor_category"]].head(10)
""")

md("""
**→ Takeaway**
- Only refunds have a **positive amount**.
- Around 2% of transactions have **implausible amounts**, for example a fast-food payment of several hundred
  thousand euros. They are spread across all classes. This looks like injected noise or a unit error (cents
  vs euros), not real behaviour.
  So the raw amount should not be trusted. Use a robust transform (`log(|amount|)`, or binning) and, in the API,
  make sure predictions don't depend heavily on it. Tree models handle this naturally.
""")

md("## 3. Target structure")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, col in zip(axes, ["minor_category", "major_category"]):
    vc = df[col].replace("", "<empty>").value_counts()
    sns.barplot(x=vc.values, y=vc.index, ax=ax, color="steelblue")
    ax.set_title(f"{col} ({vc.size} values)")
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v} ({v / len(df):.1%})", va="center", fontsize=9)
plt.tight_layout()
plt.show()
""")

code("""
# Is the hierarchy deterministic (each minor -> exactly one major)?
hier = pd.crosstab(df["minor_category"], df["major_category"].replace("", "<empty>"))
hier
""")

code("""
minor_to_major = df.groupby("minor_category")["major_category"].agg(lambda s: s.unique().tolist())
minor_to_major
""")

md("""
**→ Takeaway**
- The hierarchy is **strictly deterministic**: each minor maps to exactly one major. So we **predict only
  `minor_category`** and derive the major from the mapping. Predictions are then always consistent, and we
  need one model instead of two.
- `refund` has **no major category**, because a refund is a cash-flow type rather than a spending category.
  We return `major_category = null` for it (an explicit assumption to document).
- The classes are **imbalanced**: about 20× between `supermarkets` (29%) and `hairdresser` (1.5%).
  Use **macro-F1** as the main metric, alongside accuracy, and stratify the splits.
""")

md("## 4. The `refund` class")

code("""
pd.crosstab([df["status"], df["amount_value"] > 0], df["minor_category"] == "refund",
            rownames=["status", "amount > 0"], colnames=["is_refund"])
""")

md("""
**→ Takeaway:** `refund` is defined **exactly** by `status == "refunded"`, which is the same as `amount > 0`.
No model is needed: a **deterministic rule** handles it, and the ML model only has to learn the 11 spending classes.
The merchant of a refund is the original merchant (Apple, Carrefour…). That is why a model that ignored the
amount sign would confuse refunds with the merchant's usual category.

*Caveat:* if in production the status is not yet `refunded` at authorization time, the sign of the amount is enough.
""")

md("## 5. Merchant name: the main signal")
md("### 5.1 `title` vs `merchant_name`")

code("""
same = df["title"] == df["merchant_name"]
print(f"title == merchant_name for {same.mean():.1%} of rows")
df.loc[~same, ["merchant_name", "title", "minor_category"]].value_counts().head()
""")

code("""
empty_merchant = df["merchant_name"].str.strip() == ""
print(df.loc[empty_merchant, "minor_category"].value_counts().to_string())
print()
print("atm transactions, top merchant names:")
print(df.loc[df["minor_category"] == "atm", "merchant_name"].replace("", "<empty>").value_counts().head(8).to_string())
""")

md("""
**→ Takeaway:** `title` duplicates `merchant_name`, except when the merchant is empty, in which case title =
`RETRAIT DAB` (cash withdrawal). Use **`title` as the single text field**: it is never empty.
ATM withdrawals also appear under bank names (LA BANQUE POSTALE, CASH SERVICES…) and sometimes under raw
numeric identifiers.
""")

md("### 5.2 Cardinality and long tail")

code("""
mc = df["merchant_name"].value_counts()
print(f"{mc.size} distinct merchant names, {(mc == 1).sum()} seen only once ({(mc == 1).sum() / mc.size:.0%} of names)")
print(f"{df['merchant_id'].nunique()} distinct merchant_id; median {df.groupby('merchant_name')['merchant_id'].nunique().median():.0f} ids per name")

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(np.arange(1, mc.size + 1), mc.cumsum().values / len(df))
ax.set_xscale("log")
ax.set_xlabel("top-k merchant names (log scale)")
ax.set_ylabel("cumulative share of transactions")
ax.set_title("A few merchants dominate (APPLE.COM/BILL alone ≈ 14%), with a long tail of rare names")
plt.show()
mc.head(15)
""")

md("""
**→ Takeaway:** `merchant_id` is **finer** than the name (several points of sale per merchant), so it barely
generalizes. The name has a long tail, and many merchants in production will be **unseen**. The model has to
generalize from the *text* of the name, not memorize it.
""")

md("### 5.3 Spelling variants: normalization")

code("""
def normalize_merchant(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[^A-Z0-9 ]", " ", s)      # punctuation (*, ', ., /) -> space
    s = re.sub(r"\\d+", " ", s)             # store numbers, ids
    return re.sub(r"\\s+", "", s)           # MC DONALD S == MCDONALDS

df["merchant_norm"] = df["title"].map(normalize_merchant)
print(f"distinct names: raw={df['title'].nunique()}  ->  normalized={df['merchant_norm'].nunique()}")

examples = (df[df["merchant_norm"].str.contains("MCDONALD|CARREFOURMARKET|BURGERKING")]
            .groupby("merchant_norm")["title"].unique())
examples
""")

md("""
**→ Takeaway:** simple normalization merges many variants. Better still, **character n-grams (TF-IDF)**
capture partial matches with no hand-written rules (`AUCHAN SUPERMAR` ≈ `AUCHAN SUPERMARC`,
`UBR* PENDING.UBER.COM` ≈ `UBER *ONE MEMBERSHIP`). This should be the core of the model.
""")

md("### 5.4 Label consistency per merchant (noise ceiling)")

code("""
spend = df[df["minor_category"] != "refund"]
g = spend.groupby("merchant_norm")["minor_category"]
purity = pd.DataFrame({
    "n": g.size(),
    "n_labels": g.nunique(),
    "majority_share": g.agg(lambda s: s.value_counts(normalize=True).iloc[0]),
    "labels": g.agg(lambda s: dict(s.value_counts())),
})
multi = purity[purity["n_labels"] > 1].sort_values("n", ascending=False)
print(f"{len(multi)} / {len(purity)} normalized merchants have >1 label (refunds excluded)")

# accuracy of an oracle that predicts each merchant's majority label = ceiling for any merchant-name-only model
oracle_acc = (purity["majority_share"] * purity["n"]).sum() / purity["n"].sum()
print(f"Merchant-majority oracle accuracy (in-sample, upper bound for name-only model): {oracle_acc:.1%}")
multi.head(15)
""")

code("""
# Look at the minority labels of frequent merchants: genuine ambiguity or label noise?
for m in ["APPLECOMBILL", "BURGERKING", "AMAZONEUSARL", "INTERMARCHE"]:
    if m in purity.index:
        print(f"{m:15s} {purity.loc[m, 'labels']}")
""")

md("""
**→ Takeaway:** even unambiguous merchants carry **4–6% of off-label transactions** (McDonald's → `transport_means`,
Burger King → `supermarkets`, Netflix → `others_shopping`…). The rate is roughly the same for every large merchant,
so this looks like **uniform label noise** (synthetic dataset) rather than real ambiguity.
A few cases may be genuinely ambiguous: `APPLE.COM/BILL` is an app store, so betting apps or purchases are plausible.

Consequences:
- A name-only model is capped at about the **oracle accuracy above (~96%)**. We should not chase 100%, and test
  scores close to that ceiling are already very good.
- If noise is uniform, a model that **predicts the merchant's majority label** is more correct than the label
  itself. Some "errors" on the evaluation set are label errors. The error analysis should show some of them.
- Don't overfit to the noise: regularize, and avoid features that let the model memorize individual rows.
""")

md("## 6. Amount per category")

code("""
plot_df = spend.assign(log_amount=np.log10(spend["amount_value"].abs() + 0.01))
order = plot_df.groupby("minor_category")["log_amount"].median().sort_values().index
fig, ax = plt.subplots(figsize=(11, 5))
sns.boxplot(data=plot_df, y="minor_category", x="log_amount", order=order, showfliers=False, ax=ax, color="lightsteelblue")
ax.set_xlabel("log10(|amount|)  —  1 = 10 €, 2 = 100 €")
ax.set_title("Amount by category (outliers hidden)")
plt.show()

# ATM withdrawals are typically round amounts
spend_round = spend.assign(is_round=(spend["amount_value"].abs() % 10 == 0))
spend_round.groupby("minor_category")["is_round"].mean().sort_values(ascending=False).map("{:.0%}".format)
""")

md("""
**→ Takeaway:** the amount separates some classes. ATM withdrawals are high and often **round** multiples of 10,
multimedia and transport are small subscription or ride amounts. It is a useful **secondary feature**
(`log|amount|`, `is_round`), as long as the outliers are kept in mind.
""")

md("## 7. Categorical context features")

code("""
def norm_crosstab(col):
    ct = pd.crosstab(spend[col], spend["minor_category"], normalize="index")
    ct.insert(0, "n", spend[col].value_counts())
    return ct.sort_values("n", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, col in zip(axes, ["merchant_pan_entry_method", "digitalization_type"]):
    ct = norm_crosstab(col)
    sns.heatmap(ct.drop(columns="n"), annot=True, fmt=".0%", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 7})
    ax.set_yticklabels([f"{i} (n={n})" for i, n in ct["n"].items()], rotation=0)
    ax.set_title(f"P(category | {col})")
plt.tight_layout()
plt.show()
""")

md("""
- `merchant_pan_entry_method`: ATM withdrawals are **always `CHIP`** (97%), the card being inserted. `CHIP` is
  still shared with supermarkets and gas stations. `CARD_ON_FILE` is dominated by multimedia (subscriptions),
  and `MANUAL` by betting / transport / travel (online purchases).
- `digitalization_type`: ATM withdrawals are **never** made through a mobile wallet (`none` for 356/357).
  Besides wallets (apple_pay…), some values are **merchant tokens** (NETFLIX, SPOTIFY, DEEZER,
  MICROSOFT_NETWORK → multimedia; UBER, TAXIFY → transport), which leak the category almost directly.
""")

code("""
print(pd.crosstab(spend["pfm_recurring_frequency"].replace("", "<none>"), spend["minor_category"]).T)
print()
print("fees > 0 per class:")
print(spend.assign(has_fees=spend["fees"] > 0).groupby("minor_category")["has_fees"].mean().map("{:.1%}".format).to_string())
""")

code("""
# card_name: 30 values mixing FR and EN labels of the same products -> likely no signal on what is bought
ct = pd.crosstab(spend["card_name"], spend["minor_category"], normalize="index")
print("card_name values:", spend["card_name"].nunique())
print("max deviation of P(class | card_name) from the global P(class), averaged over cards:",
      (ct - spend["minor_category"].value_counts(normalize=True)).abs().max(axis=1).mean().round(3))
""")

md("""
**→ Takeaway**
- **Useful**: `merchant_pan_entry_method`, `digitalization_type` (one-hot), `pfm_recurring_frequency`
  (`monthly` → 193 of the 216 recurring transactions are multimedia).
- **Useless**: `fees`. Only 0.7% of rows are non-zero, at the same rate in every class.
- **Probably useless**: `card_name`. It is a product name that mixes FR and EN versions of the same cards. It
  describes the cardholder, not the purchase, and P(class | card) stays close to the global distribution.
  We will confirm with an ablation rather than assume it.
""")

md("## 8. Time")

code("""
spend = spend.assign(hour=spend["created_at"].dt.hour, dow=spend["created_at"].dt.day_of_week)
print("date range:", df["created_at"].min(), "->", df["created_at"].max())

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for ax, col, title in [(axes[0], "hour", "hour of day (UTC)"), (axes[1], "dow", "day of week (0 = Monday)")]:
    sns.heatmap(pd.crosstab(spend["minor_category"], spend[col], normalize="index"),
                cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"P({title} | category)")
plt.tight_layout()
plt.show()

weekly = df.set_index("created_at").resample("W")["minor_category"].value_counts().unstack(fill_value=0)
weekly.div(weekly.sum(axis=1), axis=0).plot.area(figsize=(12, 4), legend=False, title="Class mix per week (stable → no strong drift)")
plt.show()
""")

md("""
**→ Takeaway**
- **Hour of day** carries some signal: multimedia (29%) and travel (24%) between 0 and 5h UTC, which fits
  automatic renewals and online bookings; pharmacies in the afternoon (52% at 15–18h); restaurants and betting in the
  evening. Encode it **cyclically** (sin/cos).
- **Day of week** is weak (weekend share 21–32% across classes). We drop it, or keep only an `is_weekend` flag.
- The class mix is **stable** over the 3 months (small moves on minor classes). A stratified random split is
  acceptable. A time-based split (train on the first ~10 weeks, test on the last ~3) is the more honest choice for production, and
  we will report both.
""")

md("## 9. Generalization to unseen merchants")

code("""
from sklearn.model_selection import train_test_split

dedup = df.drop_duplicates(subset="ref_id")
spend_d = dedup[dedup["minor_category"] != "refund"]
tr, te = train_test_split(spend_d, test_size=0.2, stratify=spend_d["minor_category"], random_state=42)

seen = te["merchant_norm"].isin(set(tr["merchant_norm"]))
print(f"test transactions whose normalized merchant is unseen in train: {(~seen).mean():.1%}")

# Baselines
majority = tr["minor_category"].mode()[0]
lookup = tr.groupby("merchant_norm")["minor_category"].agg(lambda s: s.mode()[0])
pred = te["merchant_norm"].map(lookup).fillna(majority)

from sklearn.metrics import accuracy_score, f1_score
print(f"majority class baseline      : acc={accuracy_score(te['minor_category'], [majority] * len(te)):.3f}  "
      f"macro-F1={f1_score(te['minor_category'], [majority] * len(te), average='macro'):.3f}")
print(f"merchant lookup (+majority)  : acc={accuracy_score(te['minor_category'], pred):.3f}  "
      f"macro-F1={f1_score(te['minor_category'], pred, average='macro'):.3f}")
print(f"  on seen merchants   : acc={accuracy_score(te.loc[seen, 'minor_category'], pred[seen]):.3f}")
print(f"  on unseen merchants : acc={accuracy_score(te.loc[~seen, 'minor_category'], pred[~seen]):.3f}")
""")

md("""
**→ Takeaway**
- A plain **merchant lookup** already reaches about 91% accuracy, close to the ~96% noise ceiling. This is the
  baseline to beat.
- It **collapses on unseen merchants** (it falls back to the majority class). In a random split they are only about
  5% of the test set, but in production the long tail of new merchants keeps growing. This is where a text model
  (char n-grams) plus context features should add value.
- The evaluation should therefore **report seen and unseen merchants separately**. A split grouped by merchant
  (`GroupKFold`) gives the "new merchant" view directly.
""")

md("""
## Summary: decisions for modeling

| Finding | Decision |
|---|---|
| ~120 exact duplicates (same `ref_id`) | Deduplicate on `ref_id` before any split |
| `card_type`, `amount_currency` constant | Drop |
| `member_name`, `member_id` are direct PII | Not features; `member_id` only for a leakage-check split, then dropped |
| minor → major is deterministic | Predict `minor` only, derive `major` from the mapping |
| `refund` ⇔ `status=refunded` ⇔ `amount > 0`; no major | Deterministic rule upstream of the model; `major = null` |
| `title` = merchant name, or `RETRAIT DAB` if empty | Use `title` as the text field |
| Long-tail merchants, many spelling variants, unseen merchants at test time | TF-IDF **character n-grams** on the normalized name |
| Implausible amounts (~2%) | `log\\|amount\\|` + `is_round` (ATM = 100% round); robust model |
| Entry method, digitalization tokens, recurrence, hour are informative | One-hot / cyclic features |
| `fees` uninformative, `card_name` probably too | Drop `fees`; check `card_name` with an ablation |
| Imbalanced classes | Macro-F1 + accuracy, stratified split, class weights |
| ~4–6% uniform label noise, oracle ceiling ~96% | Regularize; error analysis separates noise from model errors |
| Merchant lookup baseline ≈ 91%, fails on unseen merchants | Evaluate seen / unseen merchants separately |

**Planned iteration:** majority baseline → merchant lookup → TF-IDF char n-grams + logistic regression →
add context features → (optional) gradient boosting. Evaluation on a stratified hold-out, a time-based split and a
merchant-grouped split.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "lydia-test", "display_name": "Python (lydia-test)", "language": "python"}
nbf.write(nb, sys.argv[1])
print("written", sys.argv[1])
