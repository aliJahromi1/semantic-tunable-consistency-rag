# Semantic-Aware Tunable Consistency in Distributed NoSQL Databases for AI Workloads

A two-phase research prototype and evaluation framework for **semantic-aware tunable consistency control** in Retrieval-Augmented Generation (RAG) and enterprise AI pipelines backed by distributed vector-enabled NoSQL databases (**Milvus 3.0.7**).

## Overview

Modern vector databases expose per-query consistency levels (`Eventually`, `Session`, `Bounded`, and `Strong`), yet production RAG systems typically rely on static, workload-agnostic settings. Uniform `Strong` consistency inflates tail retrieval latency under concurrent mutations—while still failing to block stale authorization leaks when access control lists (ACLs) are revoked in external Identity Providers (IdPs)—whereas uniform `Bounded` or `Eventually` reads risk injecting superseded facts, logically deleted chunks, or unauthorized records into Large Language Model (LLM) prompts.

This repository implements a **three-stage hybrid consistency control architecture** that decouples hard safety and freshness invariants from online latency–quality optimization:

1. **Pre-Retrieval `SafetyRuleEngine` (`semantic_policy.py`):** Classifies incoming requests and their document dependencies into four ascending sensitivity tiers ($C_0$–$C_3$) under a *strictest-dependency-wins* composition rule, pruning inadmissible consistency levels prior to vector search and escalating security- or revocation-sensitive queries to $C_3$ (`Strong`).
2. **Safety-Constrained `DisjointLinUCB` Controller (`linucb.py`):** Selects the lowest-latency admissible consistency level online over a 12-dimensional contextual feature representation using exact rank-1 Sherman–Morrison inverse covariance updates and safe cold-start exploration (`min_pulls_per_arm`).
3. **Authoritative `PostRetrievalValidator` (`semantic_policy.py`, `registry.py`):** Cross-checks retrieved top-$K$ candidates against a low-latency SQLite Write-Ahead Logging (WAL) metadata/ACL registry—verifying ACL permissions, monotonic document versions, publication/deletion state, and SHA-256 embedding hashes prior to LLM context assembly.

---

## Semantic Sensitivity Taxonomy ($C_0$–$C_3$)

| Class | Workload Archetype | Freshness Budget ($B_c$) | Admissible Consistency $\mathcal{A}_{\text{safe}}(c)$ | Primary Invariant |
| :--- | :--- | :---: | :--- | :--- |
| **`C0`** | Static / archival technical references & pinned historical queries | $2000\text{ ms}$ | `{Eventually, Session, Bounded, Strong}` | Minimal retrieval latency |
| **`C1`** | Internal engineering runbooks, SOPs, collaborative documentation | $1000\text{ ms}$ | `{Session, Bounded, Strong}` | Session Read-Your-Own-Writes & periodic freshness |
| **`C2`** | Real-time operational state (live pricing, inventory, telemetry) | $500\text{ ms}$ | `{Bounded, Strong}` | Hard freshness bound ($S_t \le B_{C_2}$) |
| **`C3`** | Security-sensitive records, compliance logs, revoked ACLs | $0\text{ ms}$ | `{Strong}` | Zero unauthorized exposure & zero staleness |

---

## Repository Structure

```text
rag_consistency_simulation_v0_1/
├── semantic_policy.py              # C0–C3 taxonomy, SafetyRuleEngine, PostRetrievalValidator, reward model
├── linucb.py                       # 12-dim DisjointLinUCB (Sherman–Morrison) & HybridConsistencyController
├── simulation.py                   # Phase 1 Common Random Numbers (CRN) distributed cluster simulator
├── run_hybrid_simulation.py        # Phase 1 multi-policy benchmark runner
├── run_sensitivity.py              # Phase 1 sensitivity sweeps (update intensity, alpha, reward weights)
├── plot_paper_figures.py           # Generates all 6 publication figures (300 DPI PNG + vector PDF)
├── verify_paper_numbers.py         # Audits 199 reported manuscript metrics against generated CSVs
├── build_paper_docx.py             # Builds editable Word (.docx) manuscript with native OMML equations
├── tests/                          # Phase 1 unit test suite (25 unit tests)
│   ├── test_semantic_policy.py
│   ├── test_linucb.py
│   ├── test_simulation.py
│   ├── test_hybrid_simulation.py
│   └── test_sensitivity.py
├── milvus_prototype/               # Phase 2 live concurrent prototype on Milvus 3.0.7
│   ├── docker-compose.yml          # Standalone Milvus 3.0.7 + etcd + MinIO stack
│   ├── user.yaml                   # Server config setting gracefulTime: 500 ms for Bounded reads
│   ├── milvus_store.py             # PyMilvus 3.0.4 HNSW adapter + Deterministic & MiniLM embedders
│   ├── registry.py                 # Thread/process-safe SQLite WAL authoritative metadata & ACL store
│   ├── live_pipeline.py            # End-to-end live retrieval, validation, and online bandit pipeline
│   ├── english_corpus.py           # 40-topic / 80-doc English enterprise corpus across C0–C3
│   ├── test_milvus_integration.py  # 5 live integration tests against Milvus 3.0.7
│   └── benchmark_milvus.py         # Multi-seed, process-isolated live benchmark runner
└── results/                        # Generated CSV artifacts, metadata manifests, and paper figures
    ├── hybrid_summary.csv
    ├── sensitivity/
    ├── milvus_live/
    ├── milvus_live_minilm/
    └── paper_figures/
```

---

## Prerequisites & Environment Setup

* **Operating System:** Windows 10/11 or Linux (tested on Windows 11 with Docker Desktop and Python 3.12).
* **Python:** Python 3.11 or 3.12.
* **Docker:** Docker Engine / Docker Desktop with Docker Compose v2 (required for Phase 2 live Milvus 3.0.7 evaluation).

Create and activate a virtual environment and install all required dependencies:

```bash
python -m venv .venv_milvus

# Windows PowerShell:
.venv_milvus\Scripts\Activate.ps1
# Linux / macOS:
# source .venv_milvus/bin/activate

pip install pymilvus==3.0.4 sentence-transformers matplotlib python-docx
```

Verify that `sentence-transformers/all-MiniLM-L6-v2` loads cleanly (384-dimensional normalized embeddings):

```bash
python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print('dim=', len(m.encode('Milvus tunable consistency')))"
```

---

## Phase 1: Distributed CRN Simulation & Sensitivity Sweeps

Phase 1 evaluates nine baseline and ablation policies under Common Random Numbers (CRN) across a simulated multi-node replicated vector store where `Strong` consistency incurs cross-node quorum coordination delay.

### 1. Run the Unit Test Suite (25 Tests)

```bash
python -m unittest discover -s tests -v
```

### 2. Run the Phase 1 Benchmark & Sensitivity Sweeps

```bash
python run_hybrid_simulation.py
python run_sensitivity.py
```

These scripts produce:
* `results/hybrid_summary.csv`, `results/hybrid_details.csv`, and `results/hybrid_by_class.csv`
* `results/sensitivity/update_intensity_sweep.csv`
* `results/sensitivity/alpha_sweep.csv`
* `results/sensitivity/weight_sensitivity.csv`

---

## Phase 2: Live Concurrent Prototype on Milvus 3.0.7

Phase 2 connects the identical control plane (`SafetyRuleEngine`, `DisjointLinUCB`, and `PostRetrievalValidator`) to a live containerized **Milvus 3.0.7** server backed by `etcd`, `MinIO`, and a SQLite WAL `AuthoritativeRegistry`.

### 1. Start the Milvus 3.0.7 Stack

Ensure `milvus_prototype/user.yaml` sets `queryNode.gracefulTime: 500` (500 ms bounded staleness window), then launch the containers:

```bash
cd milvus_prototype
docker compose up -d
cd ..
```

Verify connectivity to `http://127.0.0.1:19530` and run the 5 live integration tests:

```bash
python milvus_prototype/test_milvus_integration.py
```

### 2. Run Phase 2-B Multi-Seed Live Benchmark (`all-MiniLM-L6-v2`, 384-dim)

The benchmark evaluates all **9 policies** across **3 random seeds (`42, 43, 44`) $\times$ 300 queries** at two sustained concurrent write rates (**$10\text{ writes/s}$** and **$25\text{ writes/s}$**), totaling **1,800 live Milvus queries per policy**:

```bash
python milvus_prototype/benchmark_milvus.py \
  --embedder minilm \
  --queries 300 \
  --seeds 42,43,44 \
  --write-rates 10,25 \
  --c2-budget-ms 500 \
  --latency-slo-ms 15
```

> **Note on Session Isolation (`PyMilvus` `GlobalCache`):** `pymilvus.client.ts_utils` stores per-collection mutation timestamps in a process-wide singleton (`GlobalCache.collection_ts`). To prevent background ingestion writes from polluting the reader's `Session` `guarantee_timestamp` cache, `benchmark_milvus.py` isolates the concurrent mutation worker inside a separate spawned OS process (`multiprocessing.Process` with `spawn`).

*(Optional)* To run the lightweight Phase 2-A benchmark using 32-dimensional deterministic hashed vectors:

```bash
python milvus_prototype/benchmark_milvus.py --embedder deterministic --queries 300 --seeds 42 --write-rates 15
```

---

## Reproducing Paper Figures, Audits & Word Manuscript

Once Phase 1 and Phase 2-B CSV files exist under `results/`, reproduce all paper artifacts with the following three commands:

### 1. Generate Publication Figures (300 DPI PNG + Vector PDF)

```bash
python plot_paper_figures.py
```

Outputs six figures to `results/paper_figures/`:
* `fig1_phase1_ablation_tradeoff.{png,pdf}` — Phase 1 latency–reward Pareto frontier and cumulative safety violations.
* `fig2_phase1_sensitivity_sweeps.{png,pdf}` — Sensitivity to workload update intensity ($\lambda_u$) and LinUCB exploration ($\alpha$).
* `fig3_milvus_live_latency_reward.{png,pdf}` — Live Milvus 3.0.7 mean/P95 retrieval latency and hybrid reward ($\text{mean} \pm \text{std}$).
* `fig4_milvus_live_quality_safety.{png,pdf}` — Live semantic $\text{Recall}@5$ and zero-leakage safety audit across 1,800 live queries.
* `fig5_milvus_arm_adaptation.{png,pdf}` — Class-stratified consistency allocation ($C_0$–$C_3$) and contention-aware adaptation ($10 \to 25\text{ writes/s}$).
* `fig6_online_convergence_curve.{png,pdf}` — Online rolling 25-query reward convergence at $25\text{ writes/s}$.

### 2. Verify All Reported Numbers Against CSV Outputs

```bash
python verify_paper_numbers.py
```

Audits 199 reported metrics across tables and prose against `results/hybrid_summary.csv` and `results/milvus_live_minilm/*.csv`.

### 3. Build the Editable Microsoft Word Manuscript (`.docx`)

```bash
python build_paper_docx.py
```

Generates `Semantic_Aware_Tunable_Consistency_Paper.docx` (A4 layout, 2.54 cm margins, Times New Roman 12 pt, 1.5 line spacing, native editable Word OMML equations, booktabs tables, Algorithm 1 pseudocode, and embedded 300 DPI figures).

---

## Key Empirical Highlights (Live Milvus 3.0.7 + `all-MiniLM-L6-v2`)

Results aggregated across 3 seeds $\times$ 300 queries per write rate (1,800 live queries per policy):

| Policy | Write Rate | Retrieval Latency ($\text{ms}$) | P95 ($\text{ms}$) | $\text{Recall}@5$ | ACL Breaches | Integrity Breaches | Hard Aborts | Hybrid Reward $R_t$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Strong` (unvalidated) | $10/\text{s}$ | $5.22 \pm 0.45$ | $8.18$ | $0.873$ | $78$ | $3$ | $81$ | $0.7326 \pm 0.1404$ |
| `Strong+Validator` | $10/\text{s}$ | $5.37 \pm 0.43$ | $8.12$ | $0.945$ | $0$ | $0$ | $0$ | $0.8988 \pm 0.0042$ |
| `UnconstrainedLinUCB+Val` | $10/\text{s}$ | $8.13 \pm 0.84$ | $9.32$ | $0.917$ | $0$ | $0$ | $2$ | $0.8840 \pm 0.0123$ |
| `RuleOnly` | $10/\text{s}$ | $18.89 \pm 1.34$ | $127.03$ | $0.927$ | $0$ | $0$ | $0$ | $0.8754 \pm 0.0081$ |
| **`HybridRuleLinUCB` (Ours)** | $10/\text{s}$ | **$7.66 \pm 0.71$** | **$8.65$** | **$0.927$** | **$0$** | **$0$** | **$0$** | **$0.8896 \pm 0.0081$** |
| `Strong` (unvalidated) | $25/\text{s}$ | $5.79 \pm 0.37$ | $8.36$ | $0.804$ | $150$ | $2$ | $152$ | $0.5826 \pm 0.1753$ |
| `Strong+Validator` | $25/\text{s}$ | $5.80 \pm 0.57$ | $8.31$ | $0.936$ | $0$ | $0$ | $0$ | $0.8907 \pm 0.0098$ |
| `UnconstrainedLinUCB+Val` | $25/\text{s}$ | $8.65 \pm 0.20$ | $11.71$ | $0.894$ | $0$ | $0$ | $3$ | $0.8708 \pm 0.0082$ |
| `RuleOnly` | $25/\text{s}$ | $17.83 \pm 1.50$ | $118.97$ | $0.900$ | $0$ | $0$ | $1$ | $0.8629 \pm 0.0111$ |
| **`HybridRuleLinUCB` (Ours)** | $25/\text{s}$ | **$8.54 \pm 0.40$** | **$9.67$** | **$0.913$** | **$0$** | **$0$** | **$0$** | **$0.8803 \pm 0.0084$** |

---

## Citation

```bibtex
@misc{semantic_tunable_consistency_rag_2026,
  title        = {Semantic-Aware Tunable Consistency in Distributed NoSQL Databases for AI Workloads},
  year         = {2026},
  howpublished = {\url{https://github.com/aliJahromi1/semantic-tunable-consistency-rag}},
  url          = {https://github.com/aliJahromi1/semantic-tunable-consistency-rag},
  note         = {Open-source research prototype and experimental evaluation on Milvus 3.0.7}
}
```