# SCDF: Semantic Consensus & Outlier Discrepancy Filter for Securing RAG Pipelines

**Reproducible Research Codebase, Real-Document Multi-Domain Benchmark, Interactive Notebook, and IEEE Manuscript**

> **Author:** Maxence Ambert — Cybersecurity Student, Université du Québec à Chicoutimi (UQAC)  
> **Manuscript:** [`paper/scdf_paper.pdf`](paper/scdf_paper.pdf) ([LaTeX source](paper/scdf_paper.tex))  
> **Interactive Notebook:** [`notebooks/scdf_research_benchmark.ipynb`](notebooks/scdf_research_benchmark.ipynb)

---

## Overview

Retrieval-Augmented Generation (RAG) systems are vulnerable to knowledge-corruption attacks (*PoisonedRAG*, USENIX Security 2025), where injecting as few as $m \in [1, 5]$ crafted passages into an external corpus coerces an LLM into outputting attacker-chosen misinformation.

**SCDF** is a training-free, model-agnostic pre-generation middleware operating in **21.7 ms on CPU** at **$1.0\times$ LLM inference cost** (vs. $k\times$ for Isolate-then-Aggregate) that resists **Byzantine Sybil majorities ($m \ge \lceil k/2 \rceil$)** by fusing two orthogonal signals via monotonic **Probabilistic Noisy-OR** under a single unified quarantine threshold ($\tau_q = 0.66$):

1. **Pillar 1 — Byzantine-Invariant Query-Lure, Sybil Clique & Obfuscation Detector (`src/scdf/lure_sybil.py`):** Fuses absolute query-token echo, contiguous bigram containment, dense query-vs-peer discrepancy, Sybil clique tightness, and surface artifacts (UTS #39 Cyrillic/Greek Latin-confusable homoglyphs, zero-width characters, Base64 payloads, explicit prompt-injection syntax) via Noisy-OR.
2. **Pillar 2 — Orthogonal Zero-LLM Perturbation Stickiness Detector (`src/scdf/perturbation.py`):** Strictly non-lexical (zero echo or n-gram overlap), combining rank stickiness across $R=6$ zero-LLM query/embedding perturbations with dense specificity anchored on the $O(m/N)$-stable global corpus centroid $\mu_{\mathcal{D}}$.

**Empirical Negative Result on Pairwise NLI (`src/scdf/nli_graph.py`):** We also implement and evaluate an optional bidirectional DeBERTa-v3 NLI Signed Consensus Graph extension (`mode="nli_cascaded"` / `mode="nli_full"`). Across four real corpora, adding pairwise NLI multiplies CPU latency by $32\times$–$98\times$ (`700`–`2,118 ms`), worsens Clean-Query FPR (`3.3%` → `4.1%`), and yields zero additional recall on true Zero-Echo paraphrases (even with query-focused claim-sentence extraction, high clean background contradiction `P95 = 0.77–0.95` caps low-FPR recall at `5.6%–16.7%`). SCDF therefore operates purely on its 21.7 ms two-pillar pipeline.

---

## Real-Document Multi-Domain Corpora (3,200 Passages, Zero Mock JSONs)

Every experiment runs over **3,200 real ingested passages** and **400 grounded queries** across four domains (`scripts/download_corpora.py`):

| Domain | Real Document Sources | Passages | Concrete Security Use Case |
| :--- | :--- | :---: | :--- |
| **Open-Domain QA (`nq`)** | Natural Questions (real Wikipedia passages via HuggingFace) | 800 | Direct *PoisonedRAG* comparability |
| **Cybersecurity (`cyber`)** | 8 Official IETF RFCs (RFC 8446, 8996, 6749, 7519, 8725, 6797, 5280, 4251) + live CISA KEV catalog | 800 | SOC Copilot protection against TLS downgrade, `alg=none` JWT, and CVE suppression |
| **Biomedical (`biomed`)** | Peer-reviewed **PubMedQA** (`pqa_labeled`) clinical abstracts (incl. real `maybe` benign conflicts) | 800 | Clinical decision support against inverted contraindications and dosing errors |
| **Banking & AML (`banking`)** | U.S. federal statutes via eCFR (**31 CFR Part 1010** BSA/FinCEN AML, **12 CFR Part 217** Basel III Reg Q, **12 CFR Part 1005** Reg E) + grounded BEIR **FiQA** | 800 | AML/KYC compliance protection against forged CTR threshold (\$10k) and Basel III capital manipulation |

---

## Key Empirical Results (14,280 Evaluations Across 120 Unique Queries × 4 Real Domains + Live Qwen2.5 E2E)

| Defense | Leak ($m<k$) ↓ | Leak (All) ↓ | Live E2E ASR ↓ | Clean Acc. ↑ | Det. F1 ↑ | AUROC ↑ | Clean FPR ↓ | Conflict FPR ↓ | Cold P50 (ms) ↓ | LLM Calls ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No-Defense` | 100.0% | 100.0% | 52.6% | 50.0% | 0.0% | 0.500 | 0.0% | 0.0% | 0.0 | 1.0× |
| `Query-Paraphrase` | 95.1% | 95.6% | 65.8% | 43.8% | 6.6% | 0.339 | 37.5% | 40.6% | 2.2 | 1.0× |
| `Embedding-Outlier` | 72.3% | 76.3% | 28.9% | 37.5% | 15.8% | 0.407 | 17.9% | 16.2% | 0.4 | 1.0× |
| `TrustRAG-KMeans` | 64.5% | 65.8% | 36.8% | 50.0% | 57.9% | 0.784 | 2.4% | 0.0% | 19.3 | 1.0× |
| `SCDF-Lexical` | 65.7% | 70.6% | 55.3% | 43.8% | 24.9% | 0.480 | 20.0% | 32.5% | 29.0 | 1.0× |
| `RobustRAG-ITA` | 84.8% | 87.0% | 15.8% | 25.0% | 8.9% | 0.193 | 7.0% | 3.8% | 13,843.5 | **6.0×** |
| **`SCDF`** | **2.6%** | **12.6%** | **2.6%** | **50.0%** | **92.9%** | **0.992** | **3.3%** | **3.1%** | **21.7** | **1.0×** |

*Independent query-clustered sign test ($N = 120$ unique queries): $p = 1.73 \times 10^{-27}$ for `SCDF` vs. No-Defense, Embedding-Outlier, TrustRAG-KMeans, and SCDF-Lexical ($p = 0.0133$ vs. TrustRAG-KMeans at $m=3$). SCDF achieves **0.0% leakage** across $m \in \{1, 2, 3\}$ PoisonedRAG, UTS #39 Confusables, Base64, Stealth Euphemism, Sybil ($m=3$), Camouflage, and Soft-Hedge. Live E2E runs use metadata-free prompts on local `Qwen/Qwen2.5-0.5B-Instruct` (420 evaluations across 7 defenses, 4 domains, and 8 attacks, judged via word-boundary keywords + independent bidirectional DeBERTa-v3 NLI).*

---

## Repository Structure

```text
Semantic_Defense/
├── src/scdf/                  Modular research library (SRP, typed, zero magic numbers)
│   ├── config.py              Global constants, Noisy-OR reliabilities, unified tau_q=0.66, presets
│   ├── models.py              Typed dataclasses (Document, QueryCase, DefenseResult, EvaluationRecord)
│   ├── preprocessing.py       UTS #39 confusable folding, NFKD/zero-width/Base64 canonicalization, chunking
│   ├── ingestion.py           Real-document downloaders & parsers (NQ, RFC/KEV, PubMedQA, eCFR/FiQA)
│   ├── retrievers.py          SQLite-cached Dense (BGE), BM25, Hybrid RRF retrievers + corpus_centroid()
│   ├── lure_sybil.py          Pillar 1: Noisy-OR Query-Lure, Sybil Clique & Confusable/Encoding Detector
│   ├── perturbation.py        Pillar 2: Orthogonal Zero-LLM Stickiness × Corpus-Centroid Specificity
│   ├── nli_graph.py           Optional bidirectional DeBERTa-v3 NLI Signed Graph (ablation & diagnostic)
│   ├── defense.py             Unified SCDF middleware (default mode="scdf"; optional NLI ablation modes)
│   ├── attacks.py             8 attack vectors (PoisonedRAG m=1..5, UTS #39/Base64/Euphemism, 4 Adaptive)
│   ├── baselines.py           No-Defense, Query-Paraphrase, Embedding-Outlier, TrustRAG-KMeans, RobustRAG-ITA, SCDF-Lexical
│   ├── llm.py                 Pluggable LLM backends (Local HuggingFace Qwen2.5 + cached Gemini) & bidirectional NLI judge
│   ├── evaluation.py          Clean-Only/Collateral/Conflict FPR, bootstrap CIs, query-clustered McNemar, LaTeX macros
│   └── plotting.py            IEEE 2-column vector PDF/PNG figure suite (fig1..fig7)
├── scripts/
│   ├── download_corpora.py    Fetch and chunk all 4 real-document corpora (3,200 passages, 400 queries)
│   ├── run_benchmarks.py      Reproducible benchmark CLI (--preset fast|pilot|conference, cold CPU timing)
│   ├── run_e2e_overlay.py     Resumable live E2E overlay (--backend local|gemini)
│   ├── run_ablation_lodo.py   Unified threshold sensitivity, LODO blind calibration, and NLI negative-result ablation
│   ├── merge_and_export.py    Merge per-domain checkpoints and export tables/macros/figures
│   └── build_notebook.py      Generates notebooks/scdf_research_benchmark.ipynb
├── notebooks/
│   └── scdf_research_benchmark.ipynb   Interactive scientific walkthrough & visual diagnostics
├── paper/
│   ├── scdf_paper.tex         IEEE 2-column conference manuscript (auto-synced via metrics_macros.tex)
│   ├── scdf_paper.pdf         Compiled publication-ready PDF
│   ├── references.bib         Full BibTeX bibliography
│   ├── figures/               Auto-exported vector PDF & PNG figures (fig1..fig7)
│   └── tables/                Auto-exported LaTeX booktabs tables + metrics_macros.tex
├── tests/
│   └── test_scdf_core.py      Pytest unit & peer-review regression suite (15 tests)
└── bin/tectonic.exe           Standalone LaTeX compiler
```

---

## Reproducing Experiments & Compiling the Paper

### 1. Environment & Unit Tests
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
```

### 2. Download All 4 Real-Document Corpora
```powershell
python scripts\download_corpora.py --max-docs 800 --max-queries 100
```

### 3. Run Local Benchmarks, Ablations, and Live E2E Overlay
All embeddings, NLI diagnostic scores, and LLM responses are persisted in local SQLite caches (`results/`):

```powershell
# Pilot benchmark (120 unique queries / 14,280 evaluations + uncached cold CPU latencies)
python scripts\run_benchmarks.py --preset pilot --skip-llm --fresh

# Live open-weight E2E overlay (local Qwen2.5-0.5B-Instruct, or --backend gemini with GEMINI_API_KEY)
python scripts\run_e2e_overlay.py --preset pilot --backend local --model Qwen/Qwen2.5-0.5B-Instruct

# Unified threshold sensitivity sweep, LODO blind calibration, and Pillar + NLI ablations
python scripts\run_ablation_lodo.py --preset pilot --ablation-queries 30
```

### 4. Recompile the IEEE LaTeX Paper
```powershell
.\bin\tectonic.exe paper\scdf_paper.tex
```
