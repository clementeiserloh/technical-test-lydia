# 2. Modeling: experiments, simulations and choices

*Notebooks 02 to 06. Sections are numbered continuously across them (§1–11), so that "section 8" always means the
same thing.*

| Notebook | Sections |
|---|---|
| [`02_baselines`](../notebooks/02_baselines.ipynb) | §1–7: data preparation, baselines, M1, M2, tuning, ablations, hold-out, error analysis, what the model learns |
| [`03_explainability`](../notebooks/03_explainability.ipynb) | §8: exact explanations of M2 and the weak spots they reveal |
| [`04_m3_robustness`](../notebooks/04_m3_robustness.ipynb) | §9: robustness simulations, M3 candidates, threshold selection |
| [`05_boosting`](../notebooks/05_boosting.ipynb) | §10: LightGBM |
| [`06_human_review`](../notebooks/06_human_review.ipynb) | §11: calibration and review policies |

## 2.1 Framing

- **Input**: one transaction, with only the information available at transaction time.
- **Output**: `minor_category`, `major_category`, a confidence score, and whether a human should review it.
- **Pipeline**: refund rule (`amount > 0`) → model on the 11 spending classes → minor → major mapping →
  review decision (see [analysis](1_analysis.md) for why).
- **Main metric**: **macro-F1**, because the classes are imbalanced (×20). Accuracy and major-category accuracy
  are reported alongside.
- **Data split**: a 20% stratified **hold-out**, kept aside. Every selection (hyperparameters, thresholds,
  policies) is made by cross-validation or out-of-fold predictions on the remaining 80%. The hold-out is used for
  final evaluations only.

## 2.2 Three evaluation protocols

A single score hides what matters in production, so every model is evaluated three ways:

| Protocol | Question it answers | Why it is needed |
|---|---|---|
| **Stratified 5-fold CV** | How good is the model on traffic like today's? | Standard estimate; ≈ 5% of test merchants are unseen |
| **`GroupKFold` by merchant** | How good is it on a **merchant never seen** in training? | New merchants keep appearing in production, and the lookup baseline collapses on them |
| **Temporal split** (last 3 weeks as test) | Does it hold on **future** transactions? | Checks for drift |

Merchant identity for grouping is the `merchant_key`: the title reduced to its letters (`MC DONALD'S` →
`MCDONALDS`).

*Caveat found during the analysis:* the grouped protocol mixes two situations. Some "new" merchants are variants of
a known chain (`MCDONALDS` vs `MCDONALD`), others are truly unknown. About 22% of the "new-merchant" transactions
have a near variant in training (similarity ≥ 0.7). The grouped score is therefore slightly optimistic for truly
unknown merchants, and section 9 uses this similarity explicitly.

## 2.3 Baselines and first models (§3)

| Model | Stratified CV macro-F1 | New merchants macro-F1 | Temporal macro-F1 |
|---|---|---|---|
| B0: majority class | 0.042 | 0.040 | 0.043 |
| B1: merchant lookup (majority label per `merchant_key`) | 0.869 | 0.040 | 0.881 |
| M1: TF-IDF char n-grams → logistic regression | 0.905 | 0.515 | 0.920 |
| M2: M1 + context features | 0.899 | **0.663** | 0.909 |

*(M1 and M2 here use `class_weight="balanced"`; the tuning below removes it.)*

- **B1 is strong on known merchants** (0.955 accuracy on seen merchants, close to the noise ceiling) and useless
  on new ones.
- **M1** beats B1 thanks to spelling variants.
- **M2** adds little on known merchants but a lot on new ones: the amount and the entry method compensate for an
  uninformative name.
- **Temporal split**: same ranking, no visible drift.

**Why a logistic regression on character n-grams?** The signal is mostly text, with thousands of sparse features
and ~6,000 training rows. A linear model is the strong standard for this setting: fast, robust to sparsity,
regularizable, calibrated enough to rank by confidence, and **exactly explainable**. Section 10 checks that a
non-linear model does not do better.

## 2.4 Tuning and ablations (§4)

**Grid**: `C` ∈ {1, 3, 10, 30} × class weights ∈ {balanced, none}, evaluated on **both** stratified and grouped
CV. **Selection criterion, fixed beforehand: the mean macro-F1 of the two protocols**, so that a configuration
that only wins on known merchants is not selected.

- **Selected configuration**: `C = 10`, no class weights (score 0.783, vs 0.781 for `balanced`: a tie).
- **Class weighting is a trade-off**: −2 points on known merchants, +1.4 on new ones. With ~4% label noise,
  up-weighting rare classes also up-weights their noisy labels.

**Ablations** (one feature group removed at a time):

| Change | Known merchants (macro-F1 Δ) | New merchants (macro-F1 Δ) | Decision |
|---|---|---|---|
| + `card_name` | −1.4 | −3.2 | Dropped for good |
| − amount (log, round) | −0.2 | **−6.8** | Keep |
| − entry method | −0.1 | **−3.6** | Keep |
| − digitalization, − hour, − recurrence | ≈ 0 | within noise (fold std ≈ 0.10) | Kept: cheap |

## 2.5 Hold-out and error analysis (§5–6)

**M2 on the hold-out**:
- accuracy 0.935, macro-F1 0.910 (merchant lookup: 0.913 / 0.874);
- full system with the refund rule: 0.936 minor accuracy, 0.948 major accuracy.

**Classifying the errors.** Each error is compared with the merchant's usual label in training:

| Error type | Count (of 102) |
|---|---|
| Prediction = merchant's usual label → **most likely label noise** | 79 |
| Unseen merchant | 18 |
| Real model error on a known merchant | 5 |

About **3 errors out of 4 are label noise**. Measured against plausible labels, the model would be around 98.5%.
The real room for improvement is on unseen and generic names (`LA COMMUNE`, `FACILITY PARK`).

## 2.6 What the model learns (§7)

- **It learns weights on pieces of names, not names.** The most weighted n-grams are `pha` → pharmacies,
  `bet` / `pmu` → betting, `barb` → hairdresser, `uber` → transport, `dac` (Total stations) → gas stations.
- **That is what it adds over a lookup table: generalization.** Invented names never seen in the data are mostly
  classified correctly (`PHARMACIE DES TILLEULS`, `PIZZERIA DA MARIO`, `COIFFURE ELODIE`, `SHELL STATION A6`…).
  Names with no known pattern (`BOULANGERIE`, gibberish) get a **low confidence**, which is the signal for human
  review.
- **The same name in a different context can change the prediction**, and the analysis found a problem there:
  "card inserted + round amount" turns `CARREFOUR CITY` into `atm`.

## 2.7 Explainability (§8)

**Method.** For a logistic regression the explanation is **exact**. The logit gap between the predicted class and
the runner-up splits into per-feature contributions `(coef_pred − coef_runner-up) × x`, which sum exactly to
`log(p_pred / p_runner-up)`. This was checked numerically (error 1e-15). SHAP would return the same values for a
linear model.

The thousands of features are grouped into readable blocks: merchant name (all n-grams), entry method,
digitalization, amount, round amount, hour, recurrence, and the class prior (intercept).

Example: M2 on `CARREFOUR CITY`, −40 €, inserted chip card, predicted `atm` (p = 0.73) instead of `supermarkets`:

| merchant name | entry method | digitalization | round amount | amount | other | class prior |
|---|---|---|---|---|---|---|
| −5.3 | +1.6 | +1.1 | **+8.3** | −0.6 | −0.5 | −3.4 |

**What it revealed:**
- **The merchant name drives the decisions**: 63% of the decision weight on average.
- **When the context overrides the text** (1.8% of the hold-out), it is right 84% of the time. This is the intended
  behaviour on ambiguous or unseen names.
- **When the class prior overrides a weak text**, it is right only 44% of the time. These cases all have p < 0.5,
  so a review threshold catches them (section 11).
- **`is_round` can override a clear name** (+8 logits towards `atm`).

**Is `is_round` wrong, then?** No. This was checked before changing anything:
- Most round non-ATM transactions predicted `atm` are in fact **mislabeled ATM withdrawals** (`RETRAIT DAB` labeled
  `transport_means`).
- **Without `is_round`, ATM recall on new merchants drops from 0.99 to 0.17**, because the name of an unknown ATM
  operator says nothing.

The weight is justified by the data. The problem is **robustness**: a linear model cannot "ignore the round amount
when the name is clear", and real data has round purchases (fuel, hairdressers) that this synthetic set almost
lacks.

## 2.8 Robustness simulations and M3 (§9)

The hold-out barely shows the problem, because it contains almost no round purchases outside ATM and betting.
**Simulations** were therefore built to measure it:

| Simulation | Design | Why |
|---|---|---|
| **Stress test** | 1,357 hold-out transactions from **known, unambiguous** non-ATM merchants (label = the merchant's usual label, which excludes noisy rows), forced to "inserted chip, no wallet, −40 €". Metric: share predicted `atm` (should be ≈ 0) | Reproduces the production risk (round purchases) on real names |
| **Invented clear names** | 15 clear names **checked to be absent from the data** (`CARREFOUR EXPRESS LYON`, `LIDL NANTES`, `PIZZERIA DA MARIO`, `BARBIER DU MARAIS`…), same context | Same risk on names never seen. One initially chosen name (`BARBER SHOP 75`) was found in the data by the automatic check and replaced |
| **ATM recall on new merchants** | `GroupKFold` | Guard rail: the fix must not break unknown ATM operators |

**Candidates.** All were evaluated on known-merchant CV, new-merchant CV and both simulations:

| Candidate | Known macro-F1 | New macro-F1 | New ATM recall | Stress → atm | Invented → atm |
|---|---|---|---|---|---|
| M2 (reference) | 0.917 | 0.649 | 0.992 | **71%** | 87% |
| Gated, any merchant (text decides alone if p ≥ 0.6) | 0.918 | 0.636 | **0.811** | 0.4% | 13% |
| Stacking (GBM on text probabilities + context) | 0.914 | 0.612 | **0.810** | 8% | 27% |
| **Gated, known merchants** (text decides alone if p ≥ 0.6 **and** the merchant is similar to a known one) | **0.918** | **0.653** | **0.992** | **0.4%** | 47% |

- **Gating on any merchant** fixes robustness but breaks unknown ATM operators: the text model is over-confident on
  names it has never seen.
- **Gating on known merchants** keeps the best of both.

**Similarity.** Similarity is the cosine of character n-grams between the merchant key and its nearest training
key: 1 means known, low means truly unknown.

**Threshold selection, with a rule fixed before looking at the results:** among the configurations that lose
nothing against M2 on new merchants (macro-F1 and ATM recall, tolerance 0.005), take the fewest invented names sent
to `atm`, then the best known-merchant macro-F1.

| sim threshold | τ | New macro-F1 | New ATM recall | Stress → atm | Invented → atm |
|---|---|---|---|---|---|
| 0.6 | 0.6 | 0.653 | 0.992 | 0.4% | 47% |
| **0.4** | **0.6** | **0.654** | **0.992** | **0.4%** | **20%** |
| 0.2 | 0.6 | 0.640 | 0.811 ✗ | 0.4% | 13% |
| 0.4 | 0.8 | 0.653 | 0.992 | 4.4% | 40% |

**Selected M3: `sim ≥ 0.4`, `τ = 0.6`.** It is the lowest similarity threshold that keeps unknown ATM operators safe.

**M3 on the hold-out:**
- accuracy **0.938** (M2: 0.935), macro-F1 **0.915** (M2: 0.910), ATM recall 1.0;
- stress test → atm: 0.4% (M2: 71%);
- M3 is right in 4 of the 5 hold-out disagreements with M2, and M2 in none;
- the text decides alone for 97% of transactions, and the context only arbitrates for unknown or ambiguous names.

The remaining invented names sent to `atm` are far from anything known (`PIZZERIA DA MARIO`, similarity 0.29) or
uncertain (`MONOPRIX PARIS 11`): exactly the cases the review policy catches.

## 2.9 Boosting (§10)

**LightGBM** on the same sparse inputs as M2 (TF-IDF n-grams + context), with 3 configurations:

| Model | Known macro-F1 | New macro-F1 | New ATM recall | Stress → atm |
|---|---|---|---|---|
| **M3** | **0.918** | **0.654** | **0.992** | **0.4%** |
| LightGBM (3 configurations) | 0.908–0.912 | 0.627–0.636 | 0.87–0.93 | 11–33% |

Boosting is **below M3 on every metric**, and more complex trees are *less* robust. Trees split on a few n-grams
at a time and generalize less well to unseen names than a linear model over all n-grams. **M3 is kept**: it is
simpler, faster and exactly explainable. Boosting would be worth retrying with much more data or dense text
representations (see [going further](5_going_further.md)).

## 2.10 Thresholds and human review (§11)

**Goal: a hybrid system.** The model labels what it is sure about, and humans review the rest. Out-of-fold M3
predictions were collected under both regimes (known merchants, all-new merchants).

**Calibration.** At confidence ≥ 0.9 (35% of transactions), confidence matches accuracy. M3 is *under*-confident
around 0.6–0.8 (90% accuracy for 65% confidence), a side effect of the gate. Confidence is therefore reliable for
**ranking** (all that thresholds need). An isotonic calibration is needed before displaying it as a probability.

**Review policies** (out-of-fold; "accuracy" = on the auto-labeled rest):

| Policy | Known merchants: % reviewed → accuracy | New merchants: % reviewed → accuracy |
|---|---|---|
| No review | 0% → 0.941 | 0% → 0.834 |
| Confidence < 0.5 | 1.6% → 0.950 | 14% → 0.912 |
| Confidence < 0.7 | 4.4% → 0.955 | 39% → 0.938 |
| Unknown merchant (similarity < 0.4) | 3.2% → 0.953 | 22% → 0.919 |
| **P4: confidence < 0.5 OR unknown merchant** | **3.7% → 0.956** | **26% → 0.944** |
| P5: P4 OR text / context disagreement | 4.0% → 0.957 | 28% → 0.947 |
| P6: P5 OR sensitive category & confidence < 0.8 | 4.2% → 0.957 | 30% → 0.945 |

- **On known merchants**, review gains little: 89% of the remaining errors are on exactly known merchants, i.e.
  mostly label noise that no trigger can catch.
- **On new merchants**, review pays off. P4 brings accuracy from 0.834 to 0.944 (the level of known merchants) and
  catches 75% of the errors.
- **The "sensitive categories" trigger catches no additional error**, so it was dropped.
- **Selected policy: P4.** It has the best accuracy / volume trade-off, and its two reasons ("the model hesitates",
  "merchant never seen") are easy to explain to a reviewer.

**On the hold-out:** 2.4% of transactions are reviewed, accuracy on the rest goes from 0.938 to **0.946**, and
about 40% of the reviewed transactions were real errors. **In production**, the volume depends on the share of new
merchants (about 4% today, up to 26% if all merchants were new) and decreases as reviewed merchants become known.

## 2.11 Simulated data for the tests

The real dataset is not versioned, so the automated tests run on a **synthetic dataset** generated by
[`tests/conftest.py`](../tests/conftest.py). It reproduces the structure that matters:
- the 11 spending classes with realistic merchant names, amounts and entry methods;
- ATM withdrawals with round amounts and inserted cards;
- recurring subscriptions;
- refunds with positive amounts;
- 10 exact duplicates with a new `transaction_id`.

This lets the CI test the whole chain (preparation, training, quality gate, promotion, API) without any real
data. The real-data regression test then checks that the production package reproduces the notebook-04 scores
exactly (see [reproducibility](4_reproducibility.md)).

## 2.12 Decision log

| # | Step | Observation | Decision |
|---|---|---|---|
| 1 | EDA | Duplicates, refund rule, deterministic hierarchy, long tail, ~4% label noise, PII | Dedup, refund rule, predict minor only, char n-grams, no PII features |
| 2 | Baselines | Lookup: 0.95 on known merchants, 0.18 on unseen | Evaluate known / unseen separately; add the merchant-grouped protocol |
| 3 | M1 | Char n-grams handle spelling variants | Text is the core signal |
| 4 | M2 | Context helps a lot on new merchants; `card_name` hurts | Keep context, drop `card_name`; `C = 10`, no class weights |
| 5 | Explainability | Round amount + inserted card can override a clear name | Investigate robustness |
| 6 | `is_round` check | Justified by the data (mislabeled ATMs; ATM recall 0.99 → 0.17 without it) | Keep the feature, stop it from overriding clear names |
| 7 | Stress test | M2 sends 71% of known unambiguous merchants to `atm` | The hold-out hides a production risk |
| 8 | M3 | Gating on known merchants: 0.4%, no loss elsewhere | **M3 selected** (sim ≥ 0.4, τ = 0.6) |
| 9 | Boosting | Below M3 on every metric | Keep the linear M3 |
| 10 | Human review | Review pays off on new merchants; the sensitive trigger adds nothing | Policy **P4** |
