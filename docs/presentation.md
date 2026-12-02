# VoiceMiner: Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery

**B.Tech End-Semester Project | Text Analytics**  
**Institution:** Amrita Vishwa Vidyapeetham  
**Team No.:** 21

### Team Members
- **Tholeti Rishhav Sayyi** (`BL.AI.U4AID24070`)
- **Utsav D.** (`BL.AI.U4AID24071`)
- **Busireddy Lakshmi Narasimha Reddy** (`BL.AI.U4AID24086`)

- **Canonical Slide Deck (16 Slides):** [`Presentables/VoiceMiner_Presentation.pptx`](../Presentables/VoiceMiner_Presentation.pptx)
- **IEEE 7-Page Report (PDF & LaTeX):** [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf`](../Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf) | [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex`](../Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex)

---

## Slide 1: Title & Team Members
- **Title:** VoiceMiner — Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery
- **Subtitle:** B.Tech End-Semester Project | Text Analytics
- **Team No.:** 21
- **Members:**
  - Tholeti Rishhav Sayyi — `BL.AI.U4AID24070`
  - Utsav D. — `BL.AI.U4AID24071`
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

## Slide 7: Proposed Methodology (Branched Architecture Flow)
1. **Sources** (`Airline / SaaS / uploads`) $\rightarrow$ **2. Preprocess** (`Clean, dates, IDs`) $\rightarrow$ **3. Semantic NLP** (`SBERT 384-D embeddings`) $\rightarrow$ **4. Issue Discovery** (`SVD(10-D), K-Means, c-TF-IDF`)
2. Parallel feature & trend branches from Preprocessing / Semantic NLP / Issue Discovery:
   - **5a. Sentiment/Aspects** (`RoBERTa + aspects`)
   - **5b. Temporal Trends** (`Z-score, EWMA, CUSUM, Bayes`)
3. Joint prioritization & association branches:
   - **6. Priority Ranking** (`Weighted EmergingScore`)
   - **7. Factor Mining** (`Fisher, Lift, NPMI, BH-FDR`)
4. **8. Evidence Audit** (`Factor-conditioned stance: Support / Contradict / Uncertain`) $\rightarrow$ **9. Backend & Research UI** (`FastAPI + atomic AnalysisSnapshot + SQLite + React dashboard`)
- *Note:* Clusters, aspects, and temporal change-points jointly feed Ranking (6) and Candidate Factor Mining (7).

---

## Slide 8: Module-wise Methodology
| Module | Method used | Result produced |
| :--- | :--- | :--- |
| Data ingestion | CSV / JSON, validation, deduplication | Clean and traceable feedback records |
| NLP processing | SBERT, RoBERTa, aspect extraction | Embeddings, sentiment, and aspects |
| Issue discovery | TruncatedSVD, K-Means, c-TF-IDF | Cluster assignments and topic names |
| Temporal detection | Prior-only time windows, EWMA, CUSUM | Trend / surge indicators |
| Priority ranking | Weighted EmergingScore | Ranked issues and priority levels |
| Evidence assessment | Fisher, BH-FDR, Lift / NPMI, stance | Candidate factors and audited quotes |

- *Guardrail:* Timestamp gaps are reported (`>= 5` valid timestamps and `>= 50%` coverage required); missing dates are never replaced with invented current dates.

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

## Slide 11: Implementation Details
| Layer | Libraries / framework | Responsibility |
| :--- | :--- | :--- |
| Data processing | Python, pandas, NumPy | Validation, cleaning, feature alignment |
| NLP and clustering | Transformers, Sentence-Transformers, scikit-learn | Inference and semantic issue discovery |
| Statistical analysis | SciPy, NetworkX | Trend scoring, FDR, association graph |
| Backend and storage | FastAPI, SQLAlchemy, SQLite | API endpoints and persistent findings |
| Frontend | React, TypeScript, Vite | Interactive issue, evidence, and evaluation pages |

- **Demo flow:** Choose dataset $\rightarrow$ run analysis $\rightarrow$ inspect rankings $\rightarrow$ audit factors & evidence.
- **QA:** Immutable `AnalysisSnapshot` isolation, atomic SQLite rollback safety, 52 verified `pytest` tests.

---

## Slide 12: Application Interface
- **Interactive dashboard & evidence investigation (Airline demo, N = 999):**
  - **Overview Console (`ui_overview.png`):** Sentiment distribution, top extracted aspects, 7-emotion spectrum, and entity breakdown.
  - **Root-Cause Investigation (`ui_rootcause.png`):** Lift, PMI, BH-FDR candidate cards, NetworkX topology graph, and non-causal guardrail.
- Supports Airline Twitter feedback and Synthetic SaaS cross-domain switching with real-time single-text triage.

---

## Slide 13: Results and Analysis
### Clustering Benchmark ($N = 498, K = 6$, evaluated in shared 384-D space)
| Representation | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–H ↑ | Topic diversity ↑ |
| :--- | :--- | :--- | :--- | :--- |
| TF-IDF + K-Means | 0.0176 | 6.3747 | 4.56 | 0.7500 |
| SBERT + K-Means | 0.0347 | 3.8406 | 15.32 | 0.7292 |
| SBERT + SVD-10 + K-Means | 0.0384 | 3.8153 | 15.37 | 0.7292 |

### RoBERTa Sentiment Model (120 Labeled Airline Texts)
- **Accuracy:** 83.33% | **Macro-F1:** 0.7960 | **Negative Recall:** 86.49% | **Errors:** 0/120
- Embedded visuals: `svd_sweep` chart and `sentiment_cm` ($3\times3$ confusion matrix).
- *Notes:* SBERT+SVD-10 cuts clustering dimensions by 97.4% ($384 \rightarrow 10$) while scoring higher Silhouette in the shared 384-D space; absolute silhouette stays modest on continuous language manifolds, and TF-IDF gives slightly higher topic diversity.

---

## Slide 14: Ablation Study (A0–A6)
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

## Slide 15: Discussion and Limitations
### Interpretation of observed results
- The combined representation gives a small absolute improvement in clustering separation.
- Temporal and sentiment features affect issue rankings, as shown by A1 and A3.
- Evidence verification limits unsupported factor-specific support claims through abstention.

### Limitations
- Small evaluation sample; no independent incident labels for detection-time validation.
- A5 has no human-labeled stance ground truth; association does not imply causation.
- A0 uses dataset sentiment labels; broader domains and real-world data require validation.

---

## Slide 16: References
1. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP*.
2. Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. *arXiv:2203.05794*.
3. Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
4. Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate. *JRSS B*, 57(1), 289–300.
5. Cardiff NLP. `twitter-roberta-base-sentiment-latest`. *Hugging Face Model Card*.
6. CrowdFlower. *Twitter US Airline Sentiment Corpus*. Kaggle Benchmark Dataset.
7. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
8. VoiceMiner Source Code and Reproducible Experiments (Team 21): `github.com/Utsav-CODE-BOT/ta-endsem`.
