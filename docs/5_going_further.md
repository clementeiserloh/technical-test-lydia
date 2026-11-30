# 5. Going further: embeddings, LLMs, System One models

*Not implemented: this is the proposed next step, with how it would be evaluated and the risks to handle.*

## Why
M3 is close to the noise ceiling on **known merchants**. What it lacks is **world knowledge** about names it has
never seen. Character n-grams can recognize `PHARMACIE` or `PIZZERIA`, but not that `FLUNCH` is a restaurant chain,
`Betsson` a betting site or `BOULANGERIE` a bakery (the word is absent from the training data). These unseen,
uninformative names are exactly where the remaining real errors and the human-review volume come from:
- new-merchant macro-F1 ~0.65;
- up to 26% of transactions to review when all merchants are new.

Three families of models bring that knowledge, at very different costs.

| | Embedding model | LLM | System One model (e.g. TypeSafe's **Jev**) |
|---|---|---|---|
| What it brings | Semantic similarity between names (`TRATTORIA` ≈ `PIZZERIA`, `BOULANGERIE` ≈ bakery) | Knowledge of brands and businesses, reasoning on ambiguous labels | A typed answer from a fixed set (our 12 classes) **with probabilities**, by design |
| How it plugs into M3 | Extra text features for the logistic regression, or k-NN over known merchants | Fallback for uncertain / unknown merchants, constrained structured output | Fallback for uncertain / unknown merchants; its probabilities could feed the review thresholds directly |
| Latency / cost | ms per call, self-hostable, cheap | Hundreds of ms to seconds; per-token cost | Vendor reports 70–500 ms and much cheaper than frontier LLMs (self-reported) |
| Hosting / data | Can run in-house: no data leaves | External API unless self-hosted | Proprietary hosted API only |
| Explainability | Medium (nearest known merchants as evidence) | Low (generated rationale, not a faithful explanation) | Low (architecture unpublished) |
| Maturity | Mature, many open multilingual models | Mature, but non-deterministic and versions change | Early access since Sept. 2026; no paper, no public weights |

## How I would use them: escalation, not replacement
1. **Keep M3 as the first stage.** It is fast, cheap, exactly explainable and already good on known merchants.
2. **Escalate only what M3 cannot settle**: the transactions that the review policy flags (confidence < 0.5 or unknown
   merchant). That is 2.4% of today's traffic.
3. **Work at the merchant level, not the transaction level.** A merchant name needs to be classified once. Its result
   is then cached and reused for all its future transactions, which makes the cost of an LLM or Jev call negligible.
   Their answer can also go through human review before entering the merchant table.
4. **Embeddings first.** They are the cheapest step and run in-house: add multilingual sentence embeddings of the
   name as features to M3, or as a k-NN over known merchants. This should mainly help new merchants.

## Evaluation plan (same protocols as M2 / M3)
- **Main metric**: new-merchant macro-F1 (`GroupKFold` by merchant). Known-merchant scores must not drop.
- **Robustness tests**: the stress set and invented names.
- **Calibration**: compare reliability diagrams. A well-calibrated fallback would make the review thresholds more
  reliable, and this is precisely what Jev claims. It must be checked on our data.
- **Business criterion**: **review volume at equal accuracy**. If the fallback lets us send fewer transactions to
  humans without losing accuracy, it pays for itself.

## Risks to handle before production
- **Personal data**: transactions are personal data. An external API (LLM or Jev) requires a data processing
  agreement and strict minimisation: send only the merchant name and a few context fields, never member
  identifiers. Self-hosted embeddings avoid the issue.
- **Prompt injection**: merchant names are free text that a merchant controls. They must be treated as data, never
  as instructions, and the output must be constrained to the 12 labels.
- **Reproducibility**:
  - LLM answers can vary between calls and model versions, so pin versions and cache answers per merchant;
  - Jev's claims (speed, cost, calibration) are vendor-reported on the vendor's own workflows and need independent
    validation.
- **Vendor dependency**: Jev is proprietary and in early access, so plan a fallback (M3 alone + human review).

*Jev information as of November 2026, from [TypeSafe's documentation](https://docs.typesafe.ai/concepts/system-one).*
