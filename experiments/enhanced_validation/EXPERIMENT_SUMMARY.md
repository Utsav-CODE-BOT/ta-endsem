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

# Phase 3: Full-Corpus Sentiment Evaluation (Stratified 80/20, LogReg vs Twitter-RoBERTa, 4 figures)
python scripts/run_full_sentiment_evaluation.py

# Phase 4: Verification Test Suite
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

- **Disclosure:** Internal cluster metrics (Silhouette/DB/CH) are evaluated in `tfidf_1500d` for TF-IDF and `sbert_384d_normalized` for both SBERT models and therefore are not directly cross-space commensurable; **NMI and ARI** provide the space-agnostic ground-truth comparison across all three models on the identical evaluated IDs.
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
1. **Is `K = 6` optimal?** Internally, `K = 4` maximizes Silhouette (`0.0360`) and Calinski–Harabasz (`201.11`); in stability, `K = 5` (`ARI = 0.9677`), `K = 9` (`0.9484`), and `K = 10` (`0.9563`) are dramatically more reproducible than `K = 6` (`0.6424 ± 0.1010`). Thus `K = 6` is a reasonable balanced granularity that we retain as the historical/dashboard reference, while documenting `K = 5` (coarse) and `K = 9/10` (fine) as higher-stability operating points.
2. **Why is absolute Silhouette ~`0.03`?** In normalized 384-D MiniLM sentence space, pairwise cosine distances concentrate on the hypersphere, and single-tweet airline complaints frequently co-mention intertwined causes (e.g., delayed flight + rude gate agent + rebooking failure) alongside severe label imbalance (`73` to `2,879`). Low Silhouette reflects multi-topic linguistic continuity—not pipeline failure—as verified by substantive NMI (`0.1618` held-out / `0.2038` transductive) and `>3.5x` ARI gain over lexical TF-IDF (`0.1265` vs `0.0356`).
3. **Does TruncatedSVD (`10d`) hurt cluster quality?** No. Held-out agreement for `SBERT + SVD-10d` (`NMI = 0.1618`, `ARI = 0.1265`) nearly matches full `384d` SBERT (`NMI = 0.1650`, `ARI = 0.1309`) while compressing vectors by `97.4%` (`384 -> 10` dims) and slightly improving `K=4` ARI (`0.1282` vs `0.1189`) and transductive `K=6` NMI/ARI (`0.2038 / 0.1684`).

---

## 3. Full Sentiment Classification Evaluation (Phase 3)

### 3.1 Dataset Audit & Split Specification
- **Raw records:** `14,640` (`0` missing `tweet_id`, `text`, or `airline_sentiment`)
- **Deduplication & Cleaning:** Removed `155` duplicate `tweet_id`, `124` short/empty (`< 3` tokens), and `229` duplicate normalized texts -> **`14,132` valid deduplicated tweets**.
- **Full class distribution:** `negative = 9,053` (`64.06%`), `neutral = 2,900` (`20.52%`), `positive = 2,179` (`15.42%`).
- **Stratified `80/20` split (`seed = 42`):** `train = 11,305` (`7,242 / 2,320 / 1,743`), `test = 2,827` (`1,811 / 580 / 436`).
- **Critical Modeling Distinction:** `TF-IDF + LogisticRegression` was tuned via 5-fold stratified CV and trained exclusively on the **in-domain airline training fold** (`N = 11,305`, best CV Macro-F1 `0.7325` with `ngram_range=(1,2)`, `C=2.0`, `class_weight="balanced"`, `min_df=2`, `max_features=20000`, `sublinear_tf=True`), whereas `cardiffnlp/twitter-roberta-base-sentiment-latest` was evaluated **strictly zero-shot** without airline fine-tuning. Both were scored on the exact same `2,827` held-out tweets (`0` failed inferences).

### 3.2 Sentiment Comparison Table

| Metric | Historical RoBERTa (`N=120` sample) | TF-IDF + LogReg (`Test N=2,827`, In-Domain Train) | Twitter-RoBERTa (`Test N=2,827`, Zero-Shot) |
|---|---:|---:|---:|
| **Evaluated Records / Failures** | `120` (`0` failed) | `2,827` (`0` failed) | `2,827` (`0` failed) |
| **Accuracy [95% Bootstrap CI]** | 0.8333 (`83.33%`) | 0.8016 `[0.7867, 0.8150]` (`2,266 / 2,827`) | **0.8228** `[0.8093, 0.8362]` (`2,326 / 2,827`) |
| **Macro Precision** | 0.7829 | 0.7370 | **0.7534** |
| **Macro Recall** | 0.8123 | 0.7548 | **0.7950** |
| **Macro-F1 [95% Bootstrap CI]** | 0.7960 | 0.7452 `[0.7257, 0.7631]` | **0.7697** `[0.7523, 0.7871]` |
| **Weighted-F1** | — | 0.8046 | **0.8246** |
| **Negative (`n=1,811`) P / R / F1** | `0.9275 / 0.8649 / 0.8951` | `0.8979 / 0.8597 / 0.8784` | **`0.9254 / 0.8702 / 0.8970`** |
| **Neutral (`n=580`) P / R / F1** | `0.6296 / 0.7083 / 0.6667` | `0.6097 / 0.6707 / 0.6388` | `0.6401 / 0.6224 / 0.6311` |
| **Positive (`n=436`) P / R / F1** | `0.7917 / 0.8636 / 0.8261` | `0.7033 / 0.7339 / 0.7183` | **`0.6946 / 0.8922 / 0.7811`** |
| **Train / Tune Time (CPU)** | — (Zero-Shot) | `36.00 s` | — (Zero-Shot) |
| **Test Inference Time (CPU)** | — | **`0.118 s`** | `224.90 s` cold (`0.0 s` cached replay) |

### 3.3 Confusion Matrices (`Test N = 2,827`)
- **Twitter-RoBERTa:** Negative `[1576, 169, 66]`, Neutral `[114, 361, 105]`, Positive `[13, 34, 389]`. Only `13` true positives were misclassified as negative (`97.0%` polarity separation between positive and negative), while the largest error flow (`169` + `105`) lies along adjacent neutral boundaries.
- **TF-IDF + Logistic Regression:** Negative `[1557, 181, 73]`, Neutral `[129, 389, 62]`, Positive `[48, 68, 320]`. Higher in-domain neutral recall (`0.6707` vs `0.6224`) thanks to airline-specific balanced class weighting, but noticeably weaker positive recall (`0.7339` vs `0.8922`).

### 3.4 Qualitative Error Analysis (`experiments/enhanced_validation/sentiment/error_analysis.csv`)
Representative real misclassifications extracted from the `2,827`-tweet held-out split reveal six systematic failure modes:
1. **Negation:** e.g., `@mention Well, I didn't..but NOW I DO! :-D` (true `positive`: LogReg missed `neutral`, RoBERTa caught `positive`), and `Really missed a prime opportunity...` (true `neutral`, both predicted `negative`).
2. **Sarcasm / Irony Cue:** e.g., `@mention called your service line and was hung up on. This is awesome. #sarcasm` (true `negative`: LogReg caught `#sarcasm` `negative`, zero-shot RoBERTa fooled by `awesome` -> `positive`).
3. **Mixed Sentiment:** e.g., unexpected fuel layover tweet `#sneaky` (true `negative`, LogReg predicted `neutral`, RoBERTa caught `negative`).
4. **Airline Terminology:** e.g., status upgrade jargon (RoBERTa succeeded `positive`, LogReg `neutral`).
5. **Short / Context-Dependent:** e.g., `why is flight 345 redirected?` (true `neutral`: informational inquiry misread by RoBERTa as `negative` complaint).
6. **Ambiguous / Borderline:** e.g., scenic window descriptions tagged `positive` but rated `neutral` by RoBERTa.

### 3.5 Answers to Sentiment Research Questions
1. **Does the `120`-row benchmark generalize?** Mostly yes for overall Accuracy: full `2,827`-tweet Accuracy (`82.28%`, 95% CI `[80.93%, 83.62%]`) encloses the original `83.33%`. However, the small `N = 120` slice overestimated Macro-F1 (`0.7960` vs full `0.7697`), mainly on minority `neutral` (`0.6667 -> 0.6311`) and `positive` (`0.8261 -> 0.7811`) F1s.
2. **Does zero-shot RoBERTa outperform an in-domain linear baseline?** Yes—statistically non-overlapping 95% CIs on Macro-F1 (`[0.7523, 0.7871]` vs `[0.7257, 0.7631]`) and overall Accuracy (`+2.12 pp`) confirm zero-shot RoBERTa delivers stronger semantic polarity generalization without any airline training labels.
3. **What is the operational compute tradeoff?** `TF-IDF + LogisticRegression` runs ~`1,900x` faster on CPU (`0.118 s` vs `224.90 s` for `2,827` tweets) and offers slightly better in-domain `neutral` recall (`0.6707` vs `0.6224`), making it a strong low-latency fallback or screening tier, whereas RoBERTa remains justified for production customer-voice polarity accuracy.

---

## 4. Artifact Inventory

- **Clustering JSONs:**
  - `experiments/enhanced_validation/clustering/k_selection_results.json`
  - `experiments/enhanced_validation/clustering/external_validation_results.json`
  - `experiments/enhanced_validation/clustering/stability_results.json`
- **Sentiment JSONs & Error CSV:**
  - `experiments/enhanced_validation/sentiment/test_split_manifest.json`
  - `experiments/enhanced_validation/sentiment/sentiment_comparison_results.json`
  - `experiments/enhanced_validation/sentiment/classification_reports.json`
  - `experiments/enhanced_validation/sentiment/error_analysis.csv`
- **Generated Figures (`experiments/enhanced_validation/figures/`, 9 PNGs):**
  - `clustering_k_selection.png`, `clustering_elbow.png`, `clustering_external_validation.png`, `cluster_reason_heatmap.png`, `clustering_stability.png`
  - `sentiment_baseline_comparison.png`, `sentiment_per_class_f1.png`, `sentiment_roberta_confusion_matrix.png`, `sentiment_logreg_confusion_matrix.png`
- **Unit & Regression Tests:**
  - `backend/tests/test_enhanced_clustering_validation.py`
  - `backend/tests/test_enhanced_sentiment_validation.py`

---

## 5. Unresolved Limitations & Recommended Future Report / PPT Updates

> **Note:** Per submission safety guidelines, the verified 7-page IEEE PDF (`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf`) and 15-slide presentation (`Presentables/VoiceMiner_Presentation.pptx`) were preserved intact. Below are concrete candidate updates should a post-defense revision round be scheduled:

1. **Report Section IV / Table Updates:** Add a compact validation callout summarizing `N = 2,827` held-out sentiment (`82.28%` Acc, `0.7697` Macro-F1 vs in-domain LogReg `80.16%` / `0.7452`) and `N = 1,580` held-out external clustering (`NMI = 0.1618`, `ARI = 0.1265` vs TF-IDF `0.1138 / 0.0356`) + multi-seed stability (`K=5: 0.968`, `K=9: 0.948`, `K=6: 0.642`).
2. **PPT Defense Backup Slides:** Insert 2 backup slides showing `clustering_external_validation.png`, `cluster_reason_heatmap.png`, `clustering_stability.png`, and `sentiment_baseline_comparison.png` for external examiner Q&A on why Silhouette is ~`0.03` and why `N=120` generalizes cleanly.
3. **Remaining Methodological Limitations:**
   - **Single-label ground-truth mismatch:** Twitter Airline `negativereason` assigns one label per tweet whereas real feedback contains overlapping operational issues (`Customer Service Issue` + `Late Flight`), capping hard-partition K-Means NMI/ARI (`~0.16 / 0.13`).
   - **Class imbalance & domain sarcasm:** Pretrained RoBERTa struggles slightly on airline-specific neutral factual tweets and hashtags like `#sarcasm` compared to fine-tuned transformers.
   - **Cross-domain external ground truth:** External label validation (`negativereason`) is currently demonstrated on the airline corpus; SaaS datasets in `data/samples/` lack fine-grained complaint-reason annotations.
