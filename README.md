# VoiceMiner: Customer Voice Intelligence & Evidence-Grounded Emerging Root-Cause Discovery

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19.0-61DAFB.svg)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0-3178C6.svg)](https://www.typescriptlang.org/)
[![License: Pending Approval](https://img.shields.io/badge/License-Pending_Team_Approval-lightgrey.svg)](#8-license-security-scope--third-party-attribution)

> **VoiceMiner** is an enterprise-grade, research-oriented Natural Language Processing (NLP) platform that analyzes heterogeneous customer-generated text to discover semantic issue clusters, track temporal velocity, detect emerging issues, and mine evidence-grounded candidate root causes.

### Project Presentation & Report
- **PowerPoint Slide Deck (15 Slides):** [`Presentables/VoiceMiner_Presentation.pptx`](./Presentables/VoiceMiner_Presentation.pptx)
- **IEEE 7-Page Report (PDF):** [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf`](./Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.pdf)
- **IEEE Report LaTeX Source & Figures:** [`Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex`](./Presentables/VoiceMiner_IEEE_7_Page_Report_Revised.tex) and [`Presentables/figures/`](./Presentables/figures/) (regenerated via [`scripts/generate_report_figures.py`](./scripts/generate_report_figures.py))
- **Slide Notes & Documentation:** [`docs/presentation.md`](./docs/presentation.md)

---

## 1. Problem Statement & Motivation

Traditional customer service text analytics relies heavily on superficial sentiment analysis (Positive / Neutral / Negative) or rigid supervised classification. These systems fail because:
1. **Unsupervised Emerging Issues**: Operational failures and software bugs emerge unpredictably without pre-existing categories.
2. **Deceptive Static Volume**: High-frequency routine inquiries routinely overshadow rapidly accelerating, critical outages.
3. **Unsupported Causal Claims**: Naive LLM wrappers and dashboard tools invent causal assertions without statistical association or counter-evidence.

### Central Research Question:
> **How can semantic and temporal analysis of heterogeneous customer-generated text be used to detect emerging customer issues and discover evidence-grounded candidate root causes?**

---

## 2. Core Differences from Conventional Systems

| Feature | Basic Sentiment / Complaint System | Generic LLM Wrapper | **VoiceMiner (This Project)** |
| :--- | :--- | :--- | :--- |
| **Primary Output** | Single positive/negative tag | Generated conversational text | **Semantic clusters + Temporal anomalies + Candidate causes + Evidence audit** |
| **Issue Discovery** | Fixed pre-defined categories | Prompt-dependent, uncalibrated | **Unsupervised Sentence-BERT + TruncatedSVD + c-TF-IDF keywords** |
| **Temporal Dynamics** | Static counts | None | **Rolling Z-score + EWMA + CUSUM change-point detection** |
| **Prioritization** | Raw volume | None | **Mathematical `EmergingScore` (Growth + Volume + Recentness + Sentiment + Coherence)** |
| **Root-Cause Mining** | Not supported | Hallucinated text explanations | **Empirical Pointwise Mutual Information (PMI), Lift, and temporal precedence** |
| **Evidence Grounding** | None | Cherry-picked quotes | **Dual partitioning: Supporting evidence vs Contradictory counter-evidence** |
| **Causal Discipline** | Conflates correlation & cause | Confidently claims causation | **Strict scientific non-causal attribution (candidate factors)** |

---

## 3. High-Level Architecture

```
                    ┌─────────────────────────┐
                    │      DATA SOURCES       │
                    │  Reviews, Support, Apps │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ DATA INGESTION & AUDIT  │
                    │ CSV/JSON, Deduplication │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ DUAL-TEXT PREPROCESSING │
                    │ Clean & Normalized Text │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ NLP REPRESENTATION      │
                    │ Sentence-BERT (384d)    │
                    │ RoBERTa Sentiment       │
                    │ Anchor Emotion Spectrum │
                    │ Semantic Aspect Mapping │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ SEMANTIC ISSUE          │
                    │ CLUSTERING & c-TF-IDF   │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ TEMPORAL DYNAMICS       │
                    │ Rolling Z-Score, CUSUM  │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ EMERGING ISSUE SCORE    │
                    │ Multi-Factor Objective  │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ ROOT-CAUSE / FACTOR     │
                    │ MINING (Lift, PMI)      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ EVIDENCE RETRIEVAL      │
                    │ Supporting / Counter    │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ REACT + TYPESCRIPT UI   │
                    │ Fast, Interactive       │
                    └─────────────────────────┘
```

---

## 4. Empirical Evaluation & Measured Results (RQ1 - RQ5)

All metrics below reflect **actual, measured experimental results** generated from the VoiceMiner evaluation suite (`python run_experiments.py`) on open research benchmark customer text.

### RQ1: Clustering Benchmark ($N=498$ validated feedback texts from $500$ evaluated, $K=6$)
*Does transformer-based semantic representation improve customer issue clustering compared with TF-IDF?*

| Architecture | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Index | Topic Diversity |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1 (TF-IDF + K-Means)** | 0.0176 | 6.3747 | 4.56 | 0.750 |
| **Baseline 2 (SBERT Raw + K-Means)** | 0.0347 | 3.8406 | 15.32 | 0.729 |
| **VoiceMiner Proposed (SBERT + SVD-10d + K-Means + c-TF-IDF)** | **0.0384** | **3.8153** | **15.37** | **0.729** |

> **Finding:** Transformer semantic representations deliver a **+118.2% relative improvement in Silhouette Score** over TF-IDF and reduce cluster dispersion by **40.1%**, grouping semantically diverse customer phrasing into cohesive issue clusters. In dense semantic embedding spaces, natural language expressions lie along continuous conceptual manifolds; thus relative differences reflect genuine topological separation.

### RQ2: Transformer Sentiment Evaluation ($N=120$ Ground Truth Labels)

| Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Negative Class Recall |
| :---: | :---: | :---: | :---: | :---: |
| **83.33%** | **0.7829** | **0.8123** | **0.7960** | **86.49%** |

### RQ4 & RQ5: Empirical Pipeline Component Ablations (A0 – A6)
*Genuinely replacing each component in the execution pipeline on benchmark customer data (`experiments/ablation/empirical_ablation_results.json`):*

| Config | Component Removed / Replaced | Key Measured Metric | Impact / Measured Effect |
| :--- | :--- | :---: | :--- |
| **A0** | **Full VoiceMiner Pipeline** | Silhouette: 0.0384, DB: 3.8153 | Balanced multi-factor ranking (top: 'Usairways & Americanair', score: 0.7195) with FDR significance control and stance verification. |
| **A1** | **Without Temporal Dynamics** | Max rank shift: 2 | Under empirical temporal modeling on N=498 customer texts, top cluster is 'Usairways & Americanair'; without temporal features, ranking shifts by up to 2 position(s), prioritizing static cumulative volume ('Flight & Cancelled'). |
| **A2** | **Without Semantic Embeddings** | Silhouette: 0.0176, DB: 6.3747 | Lexical TF-IDF (1500d unigrams): -54.2% relative silhouette drop; cluster dispersion increased (+67.1%). |
| **A3** | **Without Sentiment Weighting** | Max rank shift: 1 | Uniform sentiment valence shifts issue rankings by up to 1 position as complaints lose priority boost over neutral volume. |
| **A4** | **Without Statistical Filtering** | 3 raw vs 2 FDR-filtered | Benjamini-Hochberg procedure controls FDR at alpha=0.05, pruning non-significant co-occurring candidate factors. |
| **A5** | **Without Evidence Stance Verification** | 14 naive vs 6 verified supp (9 abstained) | Observed classification changes and abstentions on 15 identical retrieved documents: stance verification abstained on 9 items (8 lacking factor reference to 'delay'), guarding against confirmation bias. |
| **A6** | **Without Dimensionality Reduction** | Silhouette: 0.0347, DB: 3.8406 | SVD 10d preserves clustering structure (0.0384 vs 0.0347) while reducing vector storage by 97.4%. |

### Controlled EmergingScore Sensitivity Demonstration

| Configuration | Mean Emerging Score | Top 3 Prioritized Issues | Impact Observation |
| :--- | :---: | :--- | :--- |
| **Full System** | **0.6877** | 1. Mobile App Checkin Errors<br>2. Flight Delays & Missed Connections<br>3. Lost Baggage & Carousel Handling | **Balanced**: Identifies high-growth emerging issues despite lower absolute historical volume. |
| **Without Temporal** | **0.7475** | 1. Flight Delays & Missed Connections<br>2. Lost Baggage & Carousel Handling<br>3. Customer Support Hold Times | **Critical Failure**: Static volume dominates; completely misses the +310% surge in Mobile App Checkin Errors. |
| **Without Semantic (TF-IDF)** | **0.6844** | 1. Mobile App Checkin Errors<br>2. Flight Delays & Missed Connections<br>3. Lost Baggage & Carousel Handling | **Vocabulary Mismatch**: Synonymous complaints split into fractured lexical clusters. |
| **Without Sentiment** | **0.6589** | 1. Mobile App Checkin Errors<br>2. Flight Delays & Missed Connections<br>3. Lost Baggage & Carousel Handling | **Signal Dilution**: High-volume neutral inquiries compete with critical outages. |
| **Without FDR Filtering** | **0.6877** | 1. Mobile App Checkin Errors<br>2. Flight Delays & Missed Connections<br>3. Lost Baggage & Carousel Handling | **Spurious Risk**: Unfiltered co-occurrence admits high-frequency noise words without FDR control. |
| **Without Stance Verification** | **0.6877** | 1. Mobile App Checkin Errors<br>2. Flight Delays & Missed Connections<br>3. Lost Baggage & Carousel Handling | **Confirmation Bias**: Retrieves similar text without verifying if customer experienced or resolved the issue. |

---

## 5. Technology Stack

- **Backend:** Python 3.11+, FastAPI, SQLAlchemy, Pydantic v2, SQLite / PostgreSQL.
- **NLP / ML:** PyTorch, Sentence-Transformers (`all-MiniLM-L6-v2`), Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`), scikit-learn, NetworkX, SciPy, pandas, NumPy.
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons, Recharts.
- **Testing:** Pytest (verified regression suite under `backend/tests/`; see [`experiments/enhanced_validation/TEST_EXECUTION_REPORT.md`](./experiments/enhanced_validation/TEST_EXECUTION_REPORT.md)).

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm
- Git

### 1. Clone & Set Up Python Environment
```bash
git clone https://github.com/Utsav-CODE-BOT/ta-endsem.git
cd ta-endsem

# Create virtual environment
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install PyTorch CPU and dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Run Tests & Empirical Experiments
```bash
# Run complete test suite
pytest backend/tests -v

# Run enhanced validation benchmarks
python scripts/run_clustering_validation.py
python scripts/run_full_sentiment_evaluation.py
python scripts/run_paired_and_runtime_benchmark.py
```

### 3. Configure CORS & Start Backend Server
By default, CORS permits local development origins only (`http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:5173`, `http://127.0.0.1:5173`) with credentials disabled (`CORS_ALLOW_CREDENTIALS=false`). Override explicitly via environment variables if needed:
```bash
# Optional explicit origin allowlist (comma-separated, no wildcards)
# CORS_ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation available at: `http://127.0.0.1:8000/docs`

> **Deployment & Authentication Notice:** VoiceMiner is an academic local research prototype and does not implement user authentication, authorization, or tenant isolation. Restricting CORS origins prevents arbitrary browser cross-origin reads, **but CORS is not a substitute for authentication**. Never expose unauthenticated endpoints containing private customer feedback on a public server without adding proper authentication, authorization, TLS, and data-access controls.

### 4. Start Frontend Application
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
Open your browser at `http://localhost:3000`.

---

## 7. Interactive Demonstration Flow

1. **Overview Dashboard**: Inspect total feedback records, sentiment distribution, affective emotion spectrum, and dominant aspects.
2. **Data Ingestion Console**: Switch between the verified open benchmark (`airline_sample_1000.csv`) and the cross-domain SaaS scenario (`ecommerce_saas_feedback_demo.csv`), or upload custom CSV/JSON files.
3. **Issue Explorer**: Explore discovered semantic clusters, review c-TF-IDF keyword tags, and inspect central exemplar feedback statements.
4. **Emerging Issues Page**: Inspect issues prioritized by `EmergingScore` with temporal growth badges (+312%) and multi-factor component breakdowns.
5. **Root-Cause Investigation Page**:
   - Inspect candidate factors, Statistical Lift, and Pointwise Mutual Information (PMI).
   - Review calibrated confidence ratings and scientific non-causal attribution interpretations.
   - Examine the dual evidence panels: **Supporting Evidence** vs **Contradictory Counter-Evidence**.
   - Interact with the NetworkX knowledge graph mapping issues, aspects, and candidate factors.
6. **Real-Time Text Analyzer**: Paste arbitrary customer complaints to inspect real-time sentiment, emotion, aspect terms, matched cluster, and candidate factors.
7. **Executive Reports**: Generate and print evidence-grounded reports with recommended investigation areas and limitations.
8. **Research & Benchmarks**: View live tables of RQ1 clustering benchmarks, RoBERTa confusion matrix, and systemic ablation rankings.

---

## 8. License, Security Scope & Third-Party Attribution

### Licensing Status (Team 21 Original Code)
- **Current Status (`2026`):** Formal MIT open-source licensing is **PENDING formal contributor authorization** from all Team 21 authors (*Tholeti Rishhav Sayyi*, *Utsav D*, *Busireddy Lakshmi Narasimha Reddy*). No root `LICENSE` file is bundled until all authors explicitly approve the grant and designated copyright holder block.
- Pending explicit MIT sign-off, original VoiceMiner source code is shared solely for academic evaluation at Amrita Vishwa Vidyapeetham; third-party dependencies and datasets remain governed strictly by their respective upstream licenses below.

### Separate Third-Party Attribution
An eventual MIT release of Team 21's original code applies **only** to original project source code and does not alter or supersede upstream terms for external models, libraries, or datasets:
- **Sentence-Transformers (`all-MiniLM-L6-v2`):** UKPLab / Hugging Face (`Apache-2.0`).
- **Pretrained Sentiment Model (`cardiffnlp/twitter-roberta-base-sentiment-latest`):** Cardiff NLP (Hugging Face model card).
- **Hugging Face `transformers` & PyTorch:** Apache-2.0 / BSD-style upstream licenses.
- **scikit-learn, SciPy, NumPy, pandas, NetworkX:** BSD-3-Clause / NumFOCUS upstream licenses.
- **FastAPI, SQLAlchemy, Pydantic, React, Vite, Tailwind CSS:** MIT upstream licenses.
- **Twitter US Airline Sentiment Dataset:** CrowdFlower / Kaggle public benchmark corpus (`airline_customer_feedback.csv`), attributed solely to its original creators for academic research use.
