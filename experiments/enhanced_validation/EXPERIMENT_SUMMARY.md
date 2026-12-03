# VoiceMiner — Enhanced Empirical Validation Summary

**Scope:** Additional large-scale validation of (1) **Semantic Clustering** (`ml/evaluation/clustering_k_selection.py`, `ml/evaluation/clustering_external_validation.py`) and (2) **Sentiment Classification** (`ml/evaluation/sentiment_baseline_comparison.py`).  
**Preservation Guarantee:** All original historical benchmark artifacts (`experiments/clustering_benchmark.json`, `experiments/sentiment_evaluation.json`, `experiments/ablation/empirical_ablation_results.json`) and verified submission deliverables under `Presentables/` remain completely untouched.

---

## 1. Computational Environment & Reproduction Commands

- **Python:** `3.11.9`
- **PyTorch:** `2.14.0+cpu` (`cuda_available = False`, executed on CPU)
- **Random Seed:** `42` (plus stability sweep across `[21, 42, 123]`)
- **Dataset:** `data/raw/airline_customer_feedback.csv` (`14,640` raw tweets)

```bash
# Phase 2: Enhanced Clustering Validation (K=4..12, External NMI/ARI, Stability, 5 figures)
python scripts/run_clustering_validation.py

# Phase 3: Full-Corpus Sentiment Evaluation (Stratified 80/20, LogReg 3-Fold CV vs Twitter-RoBERTa, 4 figures)
python scripts/run_full_sentiment_evaluation.py

# Paired Statistical Significance (N=5000 Bootstrap + McNemar) & Fresh Uncached Runtime Benchmark
python scripts/run_paired_and_runtime_benchmark.py

# Phases 4 & 5: EmergingScore Weight Sensitivity & Controlled Surge Benchmark
python scripts/run_emerging_score_validation.py

# Phase 6: Blind 100-Item Evidence Stance Evaluation (Pending Human Labels)
python experiments/enhanced_validation/evidence_stance/stance_evaluation.py

# Verification Test Suite (78 passed)
pytest backend/tests -v
```

---

## 2. Semantic Clustering Validation (Phase 2)

### 2.1 Dataset Preparation & Leakage-Free Protocol
- **Raw records:** `14,640`
- **Deduplicated unique `tweet_id`:** `14,485` (`155` duplicate IDs removed)
- **Negative-sentiment records (`airline_sentiment == "negative"`):** `9,082` (`0` missing `negativereason`)
- **Cleaned annotated negative records:** `9,059` (`11` short/empty `< 3` words removed; `12` duplicate normalized texts removed)
- **Primary substantive evaluation corpus (excluding `"Can't Tell"`, `n = 1,163`):** `7,896` records across `9` complaint categories:
  - `Customer Service Issue`: `2,879`
  - `Late Flight`: `1,647`
  - `Cancelled Flight`: `829`
  - `Lost Luggage`: `719`
  - `Bad Flight`: `575`
  - `Flight Booking Problems`: `522`
  - `Flight Attendant Complaints`: `475`
  - `longlines`: `177`
  - `Damaged Luggage`: `73`
- **Train / Held-Out Split:** Stratified `80/20` on `negativereason` (`seed=42`) -> `train = 6,316`, `eval = 1,580`.
- **Zero-Leakage Enforcement:** `negativereason` was strictly withheld from all text preprocessing, TF-IDF fitting, SBERT encoding, TruncatedSVD (`10d`, explained variance ratio `0.3063`), and K-Means centroid fitting. All clustering transformations and centroids were fit strictly on `train` (`N = 6,316`), and held-out external metrics (`NMI`, `ARI`, `Homogeneity`, `Completeness`, `V-Measure`) were scored exclusively on unseen `eval` (`N = 1,580`) nearest-centroid assignments. Separate transductive (`N = 7,896`) and `"Can't Tell"`-inclusive (`eval = 1,812`) runs were kept cleanly partitioned.

### 2.2 Internal K Selection (`K = 4..12`, Training Split `N = 6,316`)

| K | Silhouette (384-D) | Davies–Bouldin | Calinski–Harabasz | Inertia (SVD-10D) | Min Cluster Size | Composite Score |
|---:|---:|---:|---:|---:|---:|---:|
| **4** *(Recommended Internal)* | **0.0360** | 4.1433 | **201.11** | 898.54 | 1,158 (18.3%) | **0.9430** |
| 5 | 0.0308 | 4.2963 | 180.44 | 840.49 | 702 (11.1%) | 0.4775 |
| **6** *(Current Default)* | 0.0275 | 4.1669 | 164.69 | 797.57 | 638 (10.1%) | 0.5585 |
| 7 | 0.0242 | 4.1468 | 150.95 | 760.16 | 595 (9.4%) | 0.4598 |
| 8 | 0.0248 | 4.3164 | 139.32 | 728.00 | 553 (8.8%) | 0.1595 |
| 9 | 0.0250 | 4.2970 | 130.16 | 700.90 | 566 (9.0%) | 0.1739 |
| 10 | 0.0244 | 4.3022 | 120.73 | 678.91 | 429 (6.8%) | 0.1227 |
| 11 | 0.0243 | 4.1791 | 113.32 | 660.73 | 416 (6.6%) | 0.3085 |
| 12 | 0.0223 | **4.1096** | 106.63 | 645.80 | 374 (5.9%) | 0.3500 |

- **Findings:** Silhouette (`0.0360`) and Calinski–Harabasz (`201.11`) peak at `K = 4`, whereas Davies–Bouldin reaches its minimum at `K = 12` (`4.1096`). Within-cluster inertia decreases smoothly (`898.54 -> 645.80`) with no sharp elbow inflection, confirming continuous semantic overlap across customer feedback rather than disjoint spherical islands.

### 2.3 External Agreement Against Annotated `negativereason`

| Protocol | K | Eval N | Method | Feature Space (Internal) | NMI | ARI | Homogeneity | Completeness |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **Held-Out (Primary)** | 6 | 1,580 | TF-IDF (`1500d`) + K-Means | `tfidf_1500d` | 0.1138 | 0.0356 | 0.1045 | 0.1251 |
| **Held-Out (Primary)** | 6 | 1,580 | Raw SBERT (`384d`) + K-Means | `sbert_384d_norm` | **0.1650** | **0.1309** | **0.1622** | **0.1678** |
| **Held-Out (Primary)** | 6 | 1,580 | **SBERT + SVD-10d (Proposed)** | `sbert_384d_norm` | **0.1618** | **0.1265** | **0.1592** | **0.1644** |
| **Held-Out (`K=4`)** | 4 | 1,580 | TF-IDF (`1500d`) + K-Means | `tfidf_1500d` | 0.1317 | 0.0365 | 0.1037 | 0.1804 |
| **Held-Out (`K=4`)** | 4 | 1,580 | Raw SBERT (`384d`) + K-Means | `sbert_384d_norm` | 0.1561 | 0.1189 | 0.1337 | 0.1874 |
| **Held-Out (`K=4`)** | 4 | 1,580 | SBERT + SVD-10d (Proposed) | `sbert_384d_norm` | 0.1535 | 0.1282 | 0.1337 | 0.1802 |
| **Transductive Full-Corpus** | 6 | 7,896 | TF-IDF (`1500d`) + K-Means | `tfidf_1500d` | 0.0646 | 0.0256 | — | — |
| **Transductive Full-Corpus** | 6 | 7,896 | Raw SBERT (`384d`) + K-Means | `sbert_384d_norm` | 0.1623 | 0.1248 | — | — |
| **Transductive Full-Corpus** | 6 | 7,896 | **SBERT + SVD-10d (Proposed)** | `sbert_384d_norm` | **0.2038** | **0.1684** | — | — |
| **Sensitivity (`+Can't Tell`)** | 6 | 1,812 | TF-IDF (`1500d`) + K-Means | `tfidf_1500d` | 0.0883 | 0.0392 | 0.0821 | 0.0954 |
| **Sensitivity (`+Can't Tell`)** | 6 | 1,812 | Raw SBERT (`384d`) + K-Means | `sbert_384d_norm` | 0.1439 | 0.1000 | 0.1356 | 0.1534 |
| **Sensitivity (`+Can't Tell`)** | 6 | 1,812 | SBERT + SVD-10d (Proposed) | `sbert_384d_norm` | 0.1410 | 0.0989 | 0.1331 | 0.1500 |

- **Disclosure:** Internal cluster metrics (Silhouette/DB/CH) are evaluated in `tfidf_1500d` for TF-IDF and `sbert_384d_normalized` for both SBERT models and therefore are not directly cross-space commensurable; **NMI and ARI** provide the space-agnostic ground-truth comparison across all three models on the identical evaluated IDs. Overall NMI (`0.1618–0.1650`) and ARI (`0.1265–0.1309`) indicate **modest alignment** with human-annotated complaint categories rather than high clustering accuracy, and discovered candidate factors reflect statistical co-occurrence rather than independently validated causal root causes.
- **Matrix Caching Provenance:** Dense SBERT embeddings are verified via deterministic SHA-256 hashing over `model_name`, `model_revision`, ordered cleaned input texts, `preprocessing_signature`, and `embedding_config` (`ml/evaluation/clustering_k_selection.py`), ensuring any change to intermediate text records automatically invalidates stale caches.
- **Contingency Alignment (`Held-Out K=6`, `Proposed SVD-10d`):**
  - **Cluster 5 (Baggage Operations):** Isolates `Lost Luggage` (`108/144 = 75.0%`) and `Damaged Luggage` (`9/15 = 60.0%`).
  - **Cluster 3 (Support / Interaction):** Concentrates `Customer Service Issue` (`249/576 = 43.2%`).
  - **Cluster 4 (Schedule Disruption):** Captures `Cancelled Flight` (`83/166 = 50.0%`), `Late Flight` (`114/330 = 34.5%`), and `Flight Booking Problems` (`28/104 = 26.9%`).
  - **Cluster 0 (In-Flight & Delays):** Collects `Bad Flight` (`54/115 = 47.0%`), `Flight Attendant Complaints` (`41/95 = 43.2%`), `longlines` (`15/35 = 42.9%`), and late-flight complaints (`97/330`).

### 2.4 Multi-Seed Partition Stability (`Seeds = [21, 42, 123]`, `Train N = 6,316`)

| K | Mean Pairwise ARI ± SD | Min Pairwise ARI | Silhouette Mean ± SD |
|---:|---:|---:|---:|
| 4 | `0.8841 ± 0.0770` | 0.8286 | `0.0383 ± 0.0017` |
| **5** | **`0.9677 ± 0.0126`** | **0.9536** | `0.0306 ± 0.0003` |
| **6** | `0.6424 ± 0.1010` | 0.5314 | `0.0282 ± 0.0008` |
| 7 | `0.6073 ± 0.0811` | 0.4926 | `0.0256 ± 0.0011` |
| 8 | `0.8012 ± 0.0834` | 0.7220 | `0.0248 ± 0.0002` |
| **9** | **`0.9484 ± 0.0105`** | **0.9342** | `0.0249 ± 0.0000` |
| **10** | **`0.9563 ± 0.0167`** | **0.9410** | `0.0246 ± 0.0002` |
| 11 | `0.8006 ± 0.0927` | 0.7273 | `0.0242 ± 0.0003` |
| 12 | `0.7477 ± 0.0241` | 0.7142 | `0.0227 ± 0.0003` |

### 2.5 Answers to Clustering Research Questions
1. **Is `K = 6` optimal?** There is a multi-criteria tradeoff across internal geometry, partition stability, granularity, interpretability, and historical consistency:
   - `K = 4` achieves the highest internal composite score (`0.9430`), Silhouette (`0.0360`), and Calinski–Harabasz (`201.11`), providing coarse separation.
   - `K = 5` (`ARI = 0.9677 ± 0.0126`), `K = 9` (`0.9484 ± 0.0105`), and `K = 10` (`0.9563 ± 0.0167`) exhibit the highest multi-seed reproducibility, while `K = 12` minimizes Davies–Bouldin (`4.1096`).
   - Current default **`K = 6`** exhibits noticeably lower stability (`0.6424 ± 0.1010`) than `K = 5`, yet balances interpretable issue granularity with backwards compatibility against existing A0–A6 benchmarks. **`K = 6` is intentionally preserved as the application default**, rather than auto-switching the dashboard to `K = 4`, unless a separate product decision prioritizes coarser partitioning (`K = 5`) or finer reproducibility (`K = 9/10`).
2. **Why is absolute Silhouette ~`0.03`?** In normalized 384-D MiniLM sentence space, pairwise cosine distances concentrate on the hypersphere, and single-tweet airline complaints frequently co-mention intertwined causes (e.g., delayed flight + rude gate agent + rebooking failure) alongside severe label imbalance (`73` to `2,879`). Low Silhouette reflects multi-topic linguistic continuity. External held-out agreement against human `negativereason` labels remains modest in absolute terms (`NMI = 0.1618`, `ARI = 0.1265` at `K = 6`), while clearly exceeding lexical TF-IDF (`NMI = 0.1138`, `ARI = 0.0356`) on the same evaluated records.
3. **Does TruncatedSVD (`10d`) improve all clustering metrics?** **No.** On held-out external evaluation at `K = 6`, **Raw SBERT (`384d`) achieves slightly higher NMI (`0.1650`) and ARI (`0.1309`) than `SBERT + SVD-10d` (`NMI = 0.1618`, `ARI = 0.1265`)**; similarly at `K = 4`, Raw SBERT leads slightly on NMI (`0.1561` vs `0.1535`) while `SVD-10d` is slightly higher on ARI (`0.1282` vs `0.1189`). Rather than uniformly improving clustering quality, `TruncatedSVD` reduces the **clustering representation** from 384 to 10 dimensions (~`97.4%` dimension reduction) while retaining similar external-label agreement. Importantly, reducing clustering dimensions by `97.4%` does **not** reduce total application memory or runtime by `97.4%`, because the SBERT encoder still computes full 384-dimensional embeddings upstream.

---

## 3. Full Sentiment Classification Evaluation (Phase 3)

### 3.1 Dataset Audit & Split Specification
- **Raw records:** `14,640` (`0` missing `tweet_id`, `text`, or `airline_sentiment`)
- **Deduplication & Cleaning:** Removed `155` duplicate `tweet_id`, `124` short/empty (`< 3` tokens), and `229` duplicate normalized texts -> **`14,132` valid deduplicated tweets**.
- **Full class distribution:** `negative = 9,053` (`64.06%`), `neutral = 2,900` (`20.52%`), `positive = 2,179` (`15.42%`).
- **Stratified `80/20` split (`seed = 42`):** `train = 11,305` (`7,242 / 2,320 / 1,743`), `test = 2,827` (`1,811 / 580 / 436`).
- **Critical Modeling Distinction:** `TF-IDF + LogisticRegression` was tuned via **3-fold stratified CV** (`cv_folds = 3` in `ml/evaluation/sentiment_baseline_comparison.py`) and trained exclusively on the **in-domain airline training fold** (`N = 11,305`, best 3-fold CV Macro-F1 `0.7325` with `ngram_range=(1,2)`, `C=2.0`, `class_weight="balanced"`, `min_df=2`, `max_features=20000`, `sublinear_tf=True`), whereas `cardiffnlp/twitter-roberta-base-sentiment-latest` was evaluated **strictly zero-shot** without airline fine-tuning. Both were scored on the exact same `2,827` held-out tweets (`0` failed inferences).

### 3.2 Sentiment Comparison Table

| Metric | Historical RoBERTa (`N=120` sample) | TF-IDF + LogReg (`Test N=2,827`, In-Domain Train) | Twitter-RoBERTa (`Test N=2,827`, Zero-Shot) |
|---|---:|---:|---:|
| **Evaluated Records / Failures** | `120` (`0` failed) | `2,827` (`0` failed) | `2,827` (`0` failed) |
| **Accuracy [Individual 95% CI]** | 0.8333 (`83.33%`) | 0.8016 `[0.7867, 0.8150]` (`2,266 / 2,827`) | **0.8228** `[0.8093, 0.8362]` (`2,326 / 2,827`) |
| **Macro Precision** | 0.7829 | 0.7370 | **0.7534** |
| **Macro Recall** | 0.8123 | 0.7548 | **0.7950** |
| **Macro-F1 [Individual 95% CI]** | 0.7960 | 0.7452 `[0.7257, 0.7631]` | **0.7697** `[0.7523, 0.7871]` |
| **Weighted-F1** | — | 0.8046 | **0.8246** |
| **Negative (`n=1,811`) P / R / F1** | `0.9275 / 0.8649 / 0.8951` | `0.8979 / 0.8597 / 0.8784` | **`0.9254 / 0.8702 / 0.8970`** |
| **Neutral (`n=580`) P / R / F1** | `0.6296 / 0.7083 / 0.6667` | `0.6097 / 0.6707 / 0.6388` | `0.6401 / 0.6224 / 0.6311` |
| **Positive (`n=436`) P / R / F1** | `0.7917 / 0.8636 / 0.8261` | `0.7033 / 0.7339 / 0.7183` | **`0.6946 / 0.8922 / 0.7811`** |
| **Train / 3-Fold CV Fit Time (CPU)** | — (Zero-Shot) | `36.00 s` (`38.93 s` runtime bench) | — (Zero-Shot) |
| **Test Inference Latency (`2,827`, CPU)** | — | **`0.11467 s`** median (5 warm runs) | `213.235 s` fresh uncached (`+2.66 s` cold load) |

> **Cache vs Fresh Latency Note:** `sentiment_comparison_results.json` shows `used_cache_count = 2,827, inference_runtime_seconds = 0.0` from cached replay; true uncached CPU inference latency above comes from the dedicated reproducible benchmark in `experiments/enhanced_validation/sentiment/inference_runtime_benchmark.json` (`cache_hits = 0`).

### 3.3 Paired Statistical Significance Testing (`N = 2,827`, Seed = `42`)
Because both models' separate 95% confidence intervals **overlap** (`Accuracy`: `[0.7867, 0.8150]` vs `[0.8093, 0.8362]`; `Macro-F1`: `[0.7257, 0.7631]` vs `[0.7523, 0.7871]`), significance must be evaluated through **paired tests on identical held-out records** (`experiments/enhanced_validation/sentiment/paired_model_comparison.json`), not individual CI inspection:

- **Paired Bootstrap (`N_BOOTSTRAP = 5,000`, `RANDOM_SEED = 42`):**
  - **$\Delta$ Accuracy (RoBERTa − LogReg):** `+0.0212` (`+2.12 pp`), **Paired 95% CI = `[+0.0046, +0.0382]`** (`includes_zero = False`, significant at $\alpha = 0.05$).
  - **$\Delta$ Macro-F1 (RoBERTa − LogReg):** `+0.0246`, **Paired 95% CI = `[+0.0037, +0.0465]`** (`includes_zero = False`, significant at $\alpha = 0.05$).
- **McNemar's Exact & Continuity-Corrected Tests ($\alpha = 0.05$):**
  - 2×2 paired correctness table: `both_correct = 1,987`, `LogReg only correct = 279`, `RoBERTa only correct = 339`, `both_wrong = 222` (sum = `2,827`; `618` discordant pairs, net `+60` correct predictions for RoBERTa).
  - **Exact binomial two-sided $p$-value:** `0.017558` (`1.755774e-02 < 0.05`, statistically significant).
  - **Continuity-corrected McNemar $\chi^2$:** `5.6327` (`p = 0.017629`).

### 3.4 Fresh Uncached Inference Runtime Benchmark (`N = 2,827`, CPU, `batch_size = 64`)
From `experiments/enhanced_validation/sentiment/inference_runtime_benchmark.json`:
- **TF-IDF + Logistic Regression (warm in-memory, 5 repetitions):** `tfidf.transform` median `0.11940 s`, `clf.predict` median `0.00138 s`, combined end-to-end median **`0.11467 s`** (`std = 0.00584 s`, `24,653.4 rec/s`). Train + 3-fold CV fitting took `38.931 s`.
- **Twitter-RoBERTa (single fresh uncached pass after 16-item warmup):** Cold Hugging Face pipeline load `2.66 s`, standalone batch tokenization `0.398 s`, fresh uncached inference **`213.235 s`** (`13.26 rec/s`, `cache_hits = 0`, `cache_misses = 2,827`, `predictions_match_cached_manifest = True`); combined cold load + inference = `215.895 s` (`13.09 rec/s`).
- **Measured CPU Latency Ratio:** Warm LogReg inference is **`1,859.6x`** faster than single-run warm uncached RoBERTa inference (`1,882.8x` when including cold RoBERTa weight loading), comparing repeated warm linear CPU runs against a single full-corpus transformer CPU pass.

### 3.5 Confusion Matrices (`Test N = 2,827`)
- **Twitter-RoBERTa:** Negative `[1576, 169, 66]`, Neutral `[114, 361, 105]`, Positive `[13, 34, 389]`. Only `13` true positives were misclassified as negative (`97.0%` polarity separation between positive and negative), while the largest error flow (`169` + `105`) lies along adjacent neutral boundaries.
- **TF-IDF + Logistic Regression:** Negative `[1557, 181, 73]`, Neutral `[129, 389, 62]`, Positive `[48, 68, 320]`. Higher in-domain neutral recall (`0.6707` vs `0.6224`) thanks to airline-specific balanced class weighting, but noticeably weaker positive recall (`0.7339` vs `0.8922`).

### 3.6 Qualitative Error Analysis (`experiments/enhanced_validation/sentiment/error_analysis.csv`)
Representative real misclassifications extracted from the `2,827`-tweet held-out split reveal six systematic failure modes:
1. **Negation:** e.g., `@mention Well, I didn't..but NOW I DO! :-D` (true `positive`: LogReg missed `neutral`, RoBERTa caught `positive`), and `Really missed a prime opportunity...` (true `neutral`, both predicted `negative`).
2. **Sarcasm / Irony Cue:** e.g., `@mention called your service line and was hung up on. This is awesome. #sarcasm` (true `negative`: LogReg caught `#sarcasm` `negative`, zero-shot RoBERTa fooled by `awesome` -> `positive`).
3. **Mixed Sentiment:** e.g., unexpected fuel layover tweet `#sneaky` (true `negative`, LogReg predicted `neutral`, RoBERTa caught `negative`).
4. **Airline Terminology:** e.g., status upgrade jargon (RoBERTa succeeded `positive`, LogReg `neutral`).
5. **Short / Context-Dependent:** e.g., `why is flight 345 redirected?` (true `neutral`: informational inquiry misread by RoBERTa as `negative` complaint).
6. **Ambiguous / Borderline:** e.g., scenic window descriptions tagged `positive` but rated `neutral` by RoBERTa.

### 3.7 Answers to Sentiment Research Questions
1. **Does the `120`-row benchmark generalize?** Mostly yes for overall Accuracy: full `2,827`-tweet Accuracy (`82.28%`, 95% CI `[80.93%, 83.62%]`) encloses the original `83.33%`. However, the small `N = 120` slice overestimated Macro-F1 (`0.7960` vs full `0.7697`), mainly on minority `neutral` (`0.6667 -> 0.6311`) and `positive` (`0.8261 -> 0.7811`) F1s.
2. **Does zero-shot RoBERTa significantly outperform the in-domain linear baseline?** **Yes — on paired testing (`N = 2,827`).** Even though the separate per-model 95% CIs overlap, paired 5,000-iteration bootstrap CIs exclude zero for both $\Delta\text{Accuracy}$ (`+0.0212`, `[+0.0046, +0.0382]`) and $\Delta\text{Macro-F1}$ (`+0.0246`, `[+0.0037, +0.0465]`), and McNemar's exact test yields `p = 0.017558 < 0.05`. Notably, `TF-IDF + LogReg` still maintains higher `neutral` class recall (`0.6707` vs `0.6224`).
3. **What is the operational compute tradeoff?** On CPU (`batch_size = 64`), `TF-IDF + LogisticRegression` (`0.11467 s` median for `2,827` tweets) is `1,859.6x` faster than uncached RoBERTa (`213.235 s`) and offers slightly higher in-domain `neutral` recall (`0.6707` vs `0.6224`), making it an effective low-latency screening/fallback option while zero-shot RoBERTa provides statistically stronger overall accuracy and positive-class recall (`0.8922` vs `0.7339`).

---

## 4. Artifact Inventory

- **Clustering JSONs:**
  - `experiments/enhanced_validation/clustering/k_selection_results.json`
  - `experiments/enhanced_validation/clustering/external_validation_results.json`
  - `experiments/enhanced_validation/clustering/stability_results.json`
- **Sentiment JSONs, Paired Tests, Runtime & Error CSV:**
  - `experiments/enhanced_validation/sentiment/test_split_manifest.json`
  - `experiments/enhanced_validation/sentiment/sentiment_comparison_results.json`
  - `experiments/enhanced_validation/sentiment/classification_reports.json`
  - `experiments/enhanced_validation/sentiment/paired_model_comparison.json`
  - `experiments/enhanced_validation/sentiment/paired_model_comparison.md`
  - `experiments/enhanced_validation/sentiment/inference_runtime_benchmark.json`
  - `experiments/enhanced_validation/sentiment/error_analysis.csv`
- **Generated Figures (`experiments/enhanced_validation/figures/`, 9 PNGs):**
  - `clustering_k_selection.png`, `clustering_elbow.png`, `clustering_external_validation.png`, `cluster_reason_heatmap.png`, `clustering_stability.png`
  - `sentiment_baseline_comparison.png`, `sentiment_per_class_f1.png`, `sentiment_roberta_confusion_matrix.png`, `sentiment_logreg_confusion_matrix.png`
- **EmergingScore, Stance & Sign-Off Reports:**
  - `experiments/enhanced_validation/emerging_score/EMERGING_SCORE_VALIDATION.md` (`weight_sensitivity_results.json`, `controlled_surge_results.json`)
  - `experiments/enhanced_validation/evidence_stance/STANCE_EVALUATION_REPORT.md` (`annotation_template.csv` — `NOT RUN — AWAITING HUMAN ANNOTATIONS`)
  - `experiments/enhanced_validation/TEST_EXECUTION_REPORT.md` (`78` passed / `0` failed)
  - `experiments/enhanced_validation/FINAL_VALIDATION_REPORT.md`
- **Unit & Regression Tests:**
  - `backend/tests/test_api_security.py`
  - `backend/tests/test_enhanced_clustering_validation.py`
  - `backend/tests/test_enhanced_sentiment_validation.py`
  - `backend/tests/test_emerging_and_temporal_validation.py`
  - `backend/tests/test_evidence_stance_validation.py`

---

## 5. Submission Integration & Unresolved Methodological Limitations

> **Submission Alignment:** All enhanced validation findings—held-out clustering (`N = 1,580`), `K = 4..12` internal sweep and multi-seed stability, full held-out sentiment (`N = 2,827`, `82.28%` vs `80.16%`), paired bootstrap / McNemar significance (`p = 0.0176`), and fresh uncached CPU runtime measurements—are integrated cleanly into `Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex` (7-page IEEE PDF) and `Presentables/VoiceMiner_Presentation.pptx` (15 slides), while preserving original `N = 498` / `N = 120` historical baseline artifacts unchanged.

**Remaining Methodological Limitations:**
- **Single-label ground-truth mismatch:** Twitter Airline `negativereason` assigns one label per tweet whereas real feedback contains overlapping operational issues (`Customer Service Issue` + `Late Flight`), capping hard-partition K-Means NMI/ARI (`~0.16 / 0.13`).
- **Class imbalance & domain sarcasm:** Zero-shot RoBERTa struggles slightly on airline-specific neutral factual tweets and explicit hashtags like `#sarcasm` compared to fine-tuned transformers (`LogReg` neutral recall `0.6707` vs RoBERTa `0.6224`).
- **Associational vs causal evidence:** Fisher exact tests, Benjamini–Hochberg FDR, and Lift/NPMI quantify statistical candidate associations under stated assumptions; they do **not** establish causal root-cause identification without human verification or intervention logs.
- **Cross-domain external ground truth:** External label validation (`negativereason`) is demonstrated on the real airline corpus; SaaS samples in `data/samples/` lack fine-grained complaint-reason annotations.
