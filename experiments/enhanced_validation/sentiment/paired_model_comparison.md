# Paired Statistical Model Comparison (Held-Out Test N = 2,827)

**Models Compared on Identical Records:**
- **Model A (Zero-Shot Pretrained):** `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Model B (In-Domain Supervised Baseline, 3-Fold CV):** `TF-IDF + LogisticRegression`

**Verification:** Both classifiers' per-record predictions were aligned by exact `tweet_id` on the deterministic `seed=42` held-out test split (`N = 2,827`) and reproduced both committed 3x3 confusion matrices cell-for-cell.

## 1. Paired Bootstrap Confidence Intervals (N_BOOTSTRAP = 5,000, RANDOM_SEED = 42)

| Metric | RoBERTa | LogReg | Observed Delta (A - B) | Paired 95% Bootstrap CI | Includes Zero? | Significant (alpha = 0.05)? |
|---|---:|---:|---:|---:|---|---|
| **Accuracy** | 0.8228 | 0.8016 | +0.0212 (+2.12 pp) | [+0.0046, +0.0382] | No | Yes |
| **Macro-F1** | 0.7697 | 0.7452 | +0.0246 | [+0.0037, +0.0465] | No | Yes |

## 2. McNemar's Paired Correctness Test (alpha = 0.05)

| Paired Category | Count |
|---|---:|
| Both models correct | 1,987 |
| LogReg correct, RoBERTa wrong | 279 |
| LogReg wrong, RoBERTa correct | 339 |
| Both models wrong | 222 |
| **Total held-out tweets** | **2,827** |

- **Discordant pairs:** `618` (`339 RoBERTa-only correct` vs `279 LogReg-only correct`; net `+60` in favor of RoBERTa)
- **Exact binomial two-sided p-value:** `1.755774e-02` (significant at alpha=0.05)
- **Continuity-corrected McNemar chi-square:** `5.6327` (`p = 1.762860e-02`)

### Methodological Note
Statistical significance is evaluated exclusively through the paired bootstrap CIs on the shared tweet indices and McNemar's discordant-pair test above—not by comparing separate per-model bootstrap interval overlap.
