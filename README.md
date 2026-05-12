# 🔍 FiQA Information Retrieval Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1YB7QdI0cirx75kdGOiVueAIB-0J-LVta?usp=sharing)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTerrier](https://img.shields.io/badge/PyTerrier-Information%20Retrieval-orange)](https://github.com/terrier-org/pyterrier)

## 📌 Project Overview
This project develops an advanced **Information Retrieval (IR) pipeline** for the financial domain. Using the **FiQA (Financial Question Answering)** dataset from the BEIR benchmark, the system is designed to retrieve highly relevant financial documents in response to natural language queries.

The project explores the evolution of search systems, starting from traditional lexical matching (BM25) to pseudo-relevance feedback (RM3), custom opinion-based reranking, and finally, modern **Neural Dense Retrieval** using Bi-Encoders and FAISS indexing.

---

## ✨ Key Features & Architecture
- **Data Indexing & Cleaning:** Robust query normalization and document indexing using `PyTerrier`'s `DFIndexer`.
- **Exploratory Data Analysis (EDA):** Statistical analysis of document length distribution to understand corpus characteristics.
- **Lexical Search & Query Expansion:** Implementation of standard BM25 and RM3 mechanisms.
- **Custom Lexicon Reranking:** A tailored approach that boosts document scores based on financial sentiment keywords (e.g., "bullish", "bearish", "overvalued").
- **Dense Vector Retrieval:** Integration of `SentenceTransformers` (`all-MiniLM-L6-v2`) and `FAISS` for semantic similarity search.
- **Comprehensive Evaluation:** Benchmarking using rigorous IR metrics (`MAP`, `nDCG@5`, `nDCG@10`, `Precision@K`, `Recall@K`).

---

## 🤖 Retrieval Pipelines Evaluated

To systematically assess search performance, the project is divided into two distinct phases:

### Phase 1: Lexical Baselines & Parameter Sensitivity
Focuses on exact term matching and statistical frequency. Includes ablation studies on hyperparameters.
1. **Standard BM25:** The foundational baseline (analyzed for sensitivity to $k1$ and $b$ parameters).
2. **BM25 + RM3 (Pseudo-Relevance Feedback):** Expands original queries using terms from the top initially retrieved documents to bridge the vocabulary gap.
3. **BM25 + Opinion Lexicon Reranking:** A hybrid approach applying an $\alpha$-weighted score boost to documents containing explicit financial sentiment terms.

### Phase 2: Neural and Hybrid Retrieval (Dense Search)
Addresses the limitations of lexical models by capturing semantic meaning and implicit financial context.
1. **Dense Retrieval (Bi-Encoder + FAISS):** Documents and queries are mapped into a shared dense vector space using `sentence-transformers/all-MiniLM-L6-v2`. Retrieval is performed via high-speed approximate nearest neighbor search using inner product similarity (FAISS).
2. **Hybrid Retrieval (Lexical + Dense Fusion):** A unified ranking framework combining the exact term-matching power of BM25 with the semantic similarity of Dense Retrieval. The two result sets are fused using **Reciprocal Rank Fusion (RRF)** without requiring additional retraining. Includes a sensitivity analysis on the RRF smoothing parameter *k* (evaluating $k=60$, $k=30$, and $k=10$).

---

## 📂 Dataset
- **Source**: [BEIR Benchmark - FiQA (Test Set)](https://github.com/beir-cellar/beir)
- **Description**: Financial opinion mining and question answering corpus.
- **Components used**:
  - `Queries (Topics)`: Natural language financial questions.
  - `Qrels`: Document-level relevance judgments (ground truth).
  - `Corpus`: Raw financial documents and posts.

---

## ⚙️ Installation & Usage

1. Clone the repository:
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo>.git
cd <your-repo>