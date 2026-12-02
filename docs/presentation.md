# VoiceMiner: Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery

**B.Tech End-Semester Project | Text Analytics**  
**Institution:** Amrita Vishwa Vidyapeetham  
**Team No.:** 21

### Team Members
- **Tholeti Rishhav Sayyi** (`BL.AI.U4AID24070`)
- **Utsav D** (`BL.AI.U4AID24071`)
- **Busireddy Lakshmi Narasimha Reddy** (`BL.AI.U4AID24086`)

- **Canonical Slide Deck (15 Slides):** [`Presentables/VoiceMiner_Presentation.pptx`](../Presentables/VoiceMiner_Presentation.pptx)
- **IEEE 7-Page Report (PDF & LaTeX):** [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf`](../Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf) | [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex`](../Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex)

---

## Slide 1: Title & Team Members
- **Title:** VoiceMiner — Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery
- **Subtitle:** B.Tech End-Semester Project | Text Analytics
- **Team No.:** 21
- **Members:**
  - Tholeti Rishhav Sayyi — `BL.AI.U4AID24070`
  - Utsav D — `BL.AI.U4AID24071`
  - Busireddy Lakshmi Narasimha Reddy — `BL.AI.U4AID24086`

---

## Slide 2: Introduction
- Customer feedback comes from social media, product reviews, and support tickets.
- The same operational issue can appear in many different phrases.
- A frequent issue is not necessarily the fastest-growing or most urgent issue.
- Negative sentiment alone cannot explain which operational factor is involved.
- *Takeaway:* VoiceMiner unites semantic discovery, temporal prioritization, and traceable evidence.

---

## Slide 3: Problem Statement
- **Research problem:** To design an NLP-based system that discovers emerging issues in multi-source customer feedback, prioritizes them using temporal and sentiment signals, and identifies evidence-supported candidate factors.
- **Inputs:** Text feedback, available timestamps, source information, and metadata.
- **Outputs:** Semantic issue clusters, ranked emerging issues, candidate factors, and supporting / uncertain evidence.

---

## Slide 4: Summary of Literature
| Study | Main contribution | Role in VoiceMiner |
| :--- | :--- | :--- |
| Reimers & Gurevych (2019) | Sentence-BERT encodes semantic similarity. | Feedback text embeddings. |
| Grootendorst (2022) | c-TF-IDF extracts topic keywords. | Readable issue-cluster labels. |
| Page (1954) | CUSUM detects sustained distribution shifts. | Temporal change signals. |
| Benjamini & Hochberg (1995) | FDR adjustment for multiple tests. | Candidate-factor filtering. |

- *Note:* These methods support different tasks; VoiceMiner integrates them in one auditable workflow.

---

## Slide 5: Research Gap
| Common approach | Limitation | VoiceMiner response |
| :--- | :--- | :--- |
| Sentiment-only monitoring | Cannot group unknown issue types. | Unsupervised semantic clustering. |
| Static issue counts | Can miss small but rapidly increasing problems. | Temporal analysis and EmergingScore. |
| Co-occurrence lists | May promote incidental associations. | Fisher testing, Lift / NPMI, and FDR. |
| Similarity-only evidence | Related text may not support the hypothesis. | Factor-specific stance and abstention. |

- *Research focus:* Emerging issues and candidate associations, not verified causal inference.

---

## Slide 6: Project Objectives
1. Preprocess customer feedback while preserving text, IDs, and timestamp provenance.
2. Form issue clusters from SBERT embeddings without predefined issue classes.
3. Detect temporal increases using rolling statistics, EWMA, and CUSUM.
4. Rank issues with a multi-factor EmergingScore and confidence indicators.
5. Mine statistically associated candidate factors and retrieve evidence.
6. Evaluate the pipeline through baselines, ablations, and a working web UI.

---

## Slide 7: Proposed Methodology (Parallel Branch Architecture)
Embedded figure: [`Presentables/figures/preview/architecture.png`](../Presentables/figures/preview/architecture.png)
1. **Upstream Pipeline:** Feedback Sources (`Airline / SaaS / uploads`) $\rightarrow$ Data Ingestion (`Clean text, record IDs, timestamps, deduplication`) $\rightarrow$ Semantic NLP (`Sentence-BERT 384-D embeddings`) $\rightarrow$ Issue Discovery (`TruncatedSVD 10-D, K-Means, c-TF-IDF`) $\rightarrow$ Cluster Profiles (`Issue names, cluster IDs, coherence`).
2. **Branch A — Emerging-Issue Prioritization:** Parallel `Temporal Analysis` (`Rolling Z-score, EWMA, CUSUM, Bayesian surge` computed strictly independently of sentiment) and `Sentiment & Volume` (`RoBERTa / labels, volume, coherence`) $\rightarrow$ `EmergingScore` $\rightarrow$ `Ranked Emerging Issues`.
3. **Branch B — Candidate-Factor Investigation:** `Aspect & Metadata` (`Grammar/SBERT aspects, allowlisted metadata & entities`) $\rightarrow$ `Statistical Association` (`2x2 table, Fisher Exact Test, Lift, PMI/NPMI`) $\rightarrow$ `Benjamini–Hochberg FDR` ($\alpha = 0.05$) $\rightarrow$ `Candidate Factors` (`Non-causal + NetworkX graph`) $\rightarrow$ `Evidence Retrieval & Stance Audit` (`Supporting / Contradicting / Neutral / Uncertain`).
4. **Serving:** Both branches publish an atomic read-only `AnalysisSnapshot` $\rightarrow$ `FastAPI + SQLite` $\rightarrow$ `React / TypeScript Dashboard`.

---

## Slide 8: Methodology & Implementation
| Module / Layer | Method & Libraries | Output & Runtime Role |
| :--- | :--- | :--- |
| Ingestion & Preprocess | Python, pandas; CSV/JSON/XLS validation, dedup | Cleaned feedback, IDs & preserved timestamps |
| Semantic NLP & Aspects | Sentence-BERT (384-D), RoBERTa, anchor/rules | Embeddings, 3-class sentiment & aspects |
| Issue Clustering | scikit-learn TruncatedSVD (10-D), K-Means, c-TF-IDF | Cluster profiles, labels & empirical coherence |
| Branch A: Temporal & Score | Prior-only Z-score, EWMA, CUSUM, Bayes; Ranker | Growth trends & weighted EmergingScore |
| Branch B: Factor & Stance | SciPy Fisher test, Lift/NPMI, BH-FDR, NetworkX | Screened factors & hypothesis-checked stance |
| Serving & Research UI | FastAPI, SQLAlchemy, SQLite; React, TypeScript | Atomic `AnalysisSnapshot`, rollback & dashboard |

- **Safeguards:** Requires $\ge 5$ valid timestamps & $\ge 50\%$ coverage (else `TEMPORAL_UNAVAILABLE`) | Atomic SQLite rollback | 52 defined automated `pytest` tests.

---

## Slide 9: EmergingScore and Evidence Logic
$$\text{Score} = 0.30\,\text{Growth} + 0.20\,\text{Volume} + 0.20\,\text{Recentness} + 0.20\,\text{Negative} + 0.10\,\text{Coherence}$$

| Signal | Weight | Meaning |
| :--- | :--- | :--- |
| Growth rate | 30% | Change in issue occurrence rate |
| Issue volume | 20% | Log-scaled cluster frequency |
| Recentness | 20% | Share of records in the recent window |
| Negative sentiment | 20% | Fraction of records with negative sentiment |
| Cluster coherence | 10% | Semantic consistency of issue members |

- **Factor assessment:** Fisher exact test $\rightarrow$ BH-FDR $\rightarrow$ association strength $\rightarrow$ evidence stance (`support` / `contradict` / `uncertain`).

---

## Slide 10: Data Description
| Dataset | Records used | Purpose |
| :--- | :--- | :--- |
| Airline application sample | 1,000 raw (999 valid) | Interactive dashboard & live demo |
| Airline evaluated slice | 500 inspected; 498 valid | Clustering and empirical A0–A6 ablations |
| Airline sentiment labels | 120 labeled comments | RoBERTa sentiment evaluation |
| Synthetic SaaS / e-commerce | 500 generated entries | Cross-domain application demonstration |

- **Typical fields:** Feedback text $\cdot$ record ID $\cdot$ timestamp (when available) $\cdot$ source $\cdot$ sentiment label / rating $\cdot$ domain metadata.
- *Benchmark sampling:* Deterministic first 500 rows; 2 records filtered during preprocessing.

---

## Slide 11: Application Interface
- **Interactive dashboard & evidence investigation (Airline demo, N = 999):**
  - **Overview Console (`ui_overview_panel.png`):** Sentiment split, top extracted aspects, 7-emotion spectrum, and entities.
  - **Root-Cause Investigation (`ui_rootcause_panel.png`):** Lift, PMI, BH-FDR candidate cards, NetworkX graph, and non-causal guardrail.
- Supports Airline Twitter feedback and synthetic SaaS cross-domain switching with real-time single-text triage.

---

## Slide 12: Results and Analysis
### Clustering Benchmark ($N = 498, K = 6$)
| Representation | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–H ↑ | Topic diversity ↑ |
| :--- | :--- | :--- | :--- | :--- |
| TF-IDF + K-Means | 0.0176 | 6.3747 | 4.56 | 0.7500 |
| SBERT + K-Means | 0.0347 | 3.8406 | 15.32 | 0.7292 |
| SBERT + SVD-10 + K-Means | 0.0384 | 3.8153 | 15.37 | 0.7292 |

### RoBERTa Sentiment Model (120 Labeled Airline Texts)
- **Accuracy:** 83.33% (100/120 correct) | **Macro-F1:** 0.7960 | **Incorrect classifications:** 20/120 | **Inference failures:** 0/120
- Embedded visuals: `svd_sweep.png` and `sentiment_cm.png` ($3\times 3$ confusion matrix).
- *Geometry & interpretation notes:* SBERT+SVD-10 cuts clustering dimensions by 97.4% ($384 \rightarrow 10$). TF-IDF baseline metrics are computed in its 1,500-D TF-IDF feature space, whereas raw SBERT and SBERT+SVD-10 share the 384-D SBERT geometry; absolute silhouette scores remain modest on continuous language manifolds, and TF-IDF yields slightly higher topic diversity.

---

## Slide 13: Ablation Study (A0–A6)
| Config | Change tested | Measured observation |
| :--- | :--- | :--- |
| A0 — Reference | Full pipeline (dataset labels) | Sil. 0.0384; DB 3.8153; top 0.7195 |
| A1 — No temporal | Static volume & sentiment only | Issue ranks shift up to 2 positions; top changes |
| A2 — No SBERT | Lexical TF-IDF + K-Means | Sil. 0.0176; DB 6.3747 |
| A3 — No sentiment | Remove negative weight | Issue ranks shift up to 1 position |
| A4 — No FDR | Raw vs BH-FDR factor test | 3 raw factors $\rightarrow$ 2 retained after FDR |
| A5 — No stance | Naive sentiment vs stance rules | 14 naive vs 6 verified + 9 uncertain (top-15) |
| A6 — No SVD | Raw 384-D SBERT + K-Means | Sil. 0.0347; DB 3.8406 |

- **A5 Evidence Guard ($N = 15$):** 8 of 14 naive "supporting" quotes lacked a verified reference to candidate `'delay'`; saved A0 top issue records `0` verified supporting quotes, demonstrating honest abstention.
- *Disclaimer:* A0 uses dataset sentiment labels; A5 reports rule-based stance/abstention rather than annotated stance accuracy.

---

## Slide 14: Discussion and Limitations
### Interpretation of observed results
- The combined representation gives a small absolute improvement in clustering separation.
- Temporal and sentiment features affect issue rankings, as shown by A1 and A3.
- Evidence verification limits unsupported factor-specific support claims through abstention.

### Limitations
- Small evaluation sample; no independent incident labels for detection-time validation.
- A5 has no human-labeled stance ground truth; association does not imply causation.
- A0 uses dataset sentiment labels; broader domains and real-world data require validation.

---

## Slide 15: References
1. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP*.
2. Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794*.
3. Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
4. Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate. *JRSS B*, 57(1), 289–300.
5. Cardiff NLP. `twitter-roberta-base-sentiment-latest`. *Hugging Face Model Card*.
6. CrowdFlower. *Twitter US Airline Sentiment Corpus*. Kaggle Benchmark Dataset.
7. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
8. VoiceMiner Source Code and Reproducible Experiments (Team 21): `github.com/Utsav-CODE-BOT/ta-endsem`.
