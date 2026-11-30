# 1. Exploratory analysis: findings and decisions

*Notebook: [`notebooks/01_exploration.ipynb`](../notebooks/01_exploration.ipynb). Every number below comes from it.*

This document explains **what was looked at, what was found, and which modeling decision each finding led to**.
The goal of the exploration was not to describe the data exhaustively, but to answer the questions that shape the
model: is the data clean, what exactly must be predicted, which signals are available at transaction time, and how
good can a model possibly be.

## 1.1 Dataset at a glance

| Item | Value |
|---|---|
| Rows / columns | 8,121 transactions × 19 columns |
| Period | 2026-03-13 → 2026-06-10 (≈ 3 months, timestamps in UTC) |
| Customers | 2,395 `member_id` (median 3 transactions each) |
| Merchants | 960 distinct merchant names, 2,789 `merchant_id` |
| Targets | `minor_category` (12 classes), `major_category` (8 classes) |
| Data fingerprint (SHA-256) | `e00c3d249503c97dc64e5b014f6871e6a3114019795f0c2a7276e3cf4d5a1860` |

Before any analysis, the folder was checked for prompt injection or anti-LLM content. There was none: only accents
and genuine merchant names such as `Google Kcal AI BodyBu`.

## 1.2 Data quality

| Finding | Evidence | Decision |
|---|---|---|
| **Exact duplicates** | 120 rows identical to another on every column except `transaction_id` (same `ref_id`), spread over all classes and the whole ID range | **Deduplicate on `ref_id` before any split**. Otherwise one copy can land in train and the other in test, which inflates the scores |
| **Constant columns** | `card_type` = `lydia-card`, `amount_currency` = `EUR` | Dropped: no information. The API rejects non-EUR amounts instead of silently mis-handling them |
| **Implausible amounts** | 188 transactions (2.3%) with \|amount\| > 1,000 €, e.g. −399,180 € at a fast-food restaurant, in every class, with random values (not a cents/euros mix-up) | Amount clipped at 1,000 € and log-transformed (`log_amount`). The raw value is never trusted |
| **Empty merchant name** | 113 rows with an empty `merchant_name`: all have `title = "RETRAIT DAB"` (cash withdrawal) | Use **`title` as the single text field**: it equals `merchant_name` in 98.6% of rows and is never empty |
| **Fees** | Non-zero for 0.7% of rows, at the same rate in every class | Dropped: no signal |

## 1.3 Personal data

`member_name` (customer name) and `member_id` (unique customer identifier) are both **direct PII** in the GDPR
sense. A pseudonymous identifier is still personal data.

- **Neither is used as a feature.** This follows data minimisation: classifying one transaction does not need
  them. Per-customer history would add little anyway (median 3 transactions per customer) and would make the API
  stateful.
- **Neither is displayed** in the committed notebook outputs.
- **Neither is required or logged by the API.** A test checks this.
- `member_name` is not even unique (836 names for 2,395 customers), so it is not a usable identifier.

The data is synthetic, but the reasoning is the one a production system would need. A further point for
production: the *predicted* categories themselves can be sensitive (`pharmacies` touches on health, `betting` on
gambling), so access to and use of the predictions must be controlled.

## 1.4 Target structure

| Finding | Evidence | Decision |
|---|---|---|
| **The hierarchy is deterministic** | Each `minor_category` maps to exactly one `major_category` (crosstab, no exception) | **Predict the minor category only**, then derive the major from the mapping. One model instead of two, and the two levels can never be inconsistent |
| **`refund` has no major category** | The 123 refunds have an empty `major_category` | Return `major_category: null` for refunds (explicit, documented assumption) |
| **`refund` is a rule, not a pattern** | `refund` ⇔ `status = refunded` ⇔ `amount > 0` (exact, 123/123, no exception) | **Deterministic rule upstream of the model.** The sign of the amount is used rather than the status, because the status may not be `refunded` yet at authorization time. The model only learns the 11 spending classes |
| **Imbalanced classes** | From `supermarkets` (29%) to `hairdresser` (1.5%), a ×20 ratio | **Macro-F1** as the main metric (each class counts equally), alongside accuracy; stratified splits |

## 1.5 The merchant name is the main signal

| Finding | Evidence | Decision |
|---|---|---|
| **Long tail** | 389 of the 960 names (41%) appear only once; `APPLE.COM/BILL` alone is ≈ 14% of transactions | The model must generalize from the *text* of the name, not memorize names |
| **Spelling variants** | `MC DONALD'S`, `MC DONALD S`, `MCDONALDS 921` ...; a simple normalization brings 960 names down to 865 | **TF-IDF on character n-grams** (2–5 characters). It captures partial matches with no hand-written rules (`AUCHAN SUPERMAR` ≈ `AUCHAN SUPERMARC`) |
| **`merchant_id` is finer than the name** | Median 2 IDs per name (one per point of sale) | Not used: it barely generalizes |
| **New merchants matter** | A merchant lookup gets 94.8% on known merchants but 18% on unseen ones | Every evaluation reports **known and unseen merchants separately**, and a protocol grouped by merchant is added (see [modeling](2_modeling.md)) |

## 1.6 Label noise: the ceiling

Even unambiguous merchants carry off-label transactions: McDonald's → `transport_means`, Burger King →
`supermarkets`, `RETRAIT DAB` withdrawals → `transport_means`. **116 of the 859 normalized merchants have more than
one label.**

The second analysis pass characterized this noise precisely:
- **The rate is constant**: about 4% for every large merchant. It does not depend on any other column (entry
  method, wallet, amount, hour, card). These rows **cannot be predicted** from the data.
- **The wrong label is not random**: it is always a *plausible neighbour* class (supermarkets ↔ restaurants or
  others_shopping, multimedia ↔ betting, restaurants → transport_means). These label errors therefore look like
  "logical" confusions and must not be mistaken for model weaknesses.

Consequences:
- **A ceiling of about 96%**: an oracle predicting each merchant's majority label reaches 96.1% (in-sample).
- **Some "errors" on the test set are label errors.** The error analysis has to separate them from real model
  errors (done in notebook 02, section 6).
- **No chasing 100%.** Regularize, and avoid features that let the model memorize individual rows.

## 1.7 Context features

The context matters when the name is not enough. Each feature was checked against the target:

| Feature | Finding | Decision |
|---|---|---|
| `merchant_pan_entry_method` | ATM withdrawals are 97% `CHIP` (card inserted). `CARD_ON_FILE` points to subscriptions, `MANUAL` to online betting / transport | One-hot |
| `digitalization_type` | Wallets (`apple_pay`…) and **merchant tokens** (`NETFLIX`, `SPOTIFY`, `UBER`, `TAXIFY`…) that almost give the category away; ATM withdrawals are never made through a wallet | One-hot (rare values grouped) |
| Amount | ATM amounts are high and **100% round** (multiples of 10, vs ≈ 0% for most other classes; betting 27%) | `log_amount` (clipped) and `is_round` |
| `pfm_recurring_frequency` | 193 of the 216 `monthly` transactions are multimedia | Binary `is_monthly` |
| Hour | Multimedia and travel at night (automatic renewals, online bookings), pharmacies in the afternoon, restaurants in the evening | Cyclic encoding (sin / cos) |
| Day of week | Weekend share 21–32% for every class | Dropped |
| `card_name` | 30 values mixing French and English names of the same products; it describes the customer, not the purchase | Excluded by default, **confirmed by ablation** in notebook 02 (it hurts) |

**Time stability.** The class mix is stable over the 3 months. A random stratified split is acceptable, and a
temporal split is reported too.

## 1.8 Summary: decisions carried into modeling

| Finding | Decision |
|---|---|
| 120 exact duplicates | Deduplicate on `ref_id` before splitting |
| Constant columns, fees | Drop |
| `member_id`, `member_name` are direct PII | Never used, displayed or logged |
| minor → major is deterministic | Predict the minor category, derive the major |
| `refund` ⇔ amount > 0 | Rule upstream of the model; `major = null` |
| `title` is never empty | Single text field |
| Long tail, spelling variants, unseen merchants | Character n-grams; evaluate known and unseen merchants separately |
| Implausible amounts | Clip + log; `is_round` |
| Informative context (entry method, wallet tokens, recurrence, hour) | One-hot / binary / cyclic features |
| Imbalanced classes | Macro-F1, stratified splits |
| ~4% label noise | Expect a ~96% ceiling; error analysis separates noise from model errors |
