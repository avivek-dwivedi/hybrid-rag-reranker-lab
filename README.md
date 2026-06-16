<p align="center">
  <img src="assets/logo.svg" alt="Hybrid RAG with Reranker logo" width="900" />
</p>

<h1 align="center">Hybrid RAG with Reranker</h1>

<p align="center">
  Reference implementation of a fully local hybrid RAG pipeline with dense retrieval, BM25, RRF fusion, cross-encoder reranking, and stage-level inspection.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-22C55E" alt="MIT License" />
  <img src="https://img.shields.io/badge/Local-Ollama-111827" alt="Local Ollama" />
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant-C026D3" alt="Qdrant" />
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#setup">Setup</a> •
  <a href="#execution-flow">Execution Flow</a> •
  <a href="#streamlit-ui">Streamlit UI</a> •
  <a href="#configuration">Configuration</a> •
  <a href="#v2-roadmap">V2 Roadmap</a> •
  <a href="#license">License</a> •
  <a href="#implementation-notes">Implementation Notes</a>
</p>

## Overview

This repository implements a local retrieval-augmented generation stack composed of:

- Dense retrieval with Qdrant and Ollama embeddings
- Sparse retrieval with BM25
- Hybrid fusion with RRF and weighted score fusion
- Cross-encoder reranking for final candidate ordering
- Local answer generation with Ollama
- Streamlit visualization of retrieval stages

The retrieval pipeline is implemented with explicit components rather than a framework-heavy abstraction layer. That keeps retrieval, fusion, reranking, and prompt assembly directly inspectable from the code and UI.

## Architecture

```mermaid
flowchart LR
    A[User Query] --> B[Dense Retriever]
    A --> C[BM25 Retriever]
    B --> D[Hybrid Fusion]
    C --> D
    D --> E{Reranker enabled?}
    E -- yes --> F[Cross-Encoder Reranker]
    E -- no --> G[Top Context Chunks]
    F --> G
    G --> H[Ollama LLM]
    H --> I[Answer + Sources + UI Flow]
```

## Repository Layout

```text
rag_hybrid_reranker_ollama_lab/
├── app.py
├── main.py
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── README.md
├── QUICKSTART.md
├── DOCKER_SETUP.md
├── assets/
│   └── logo.svg
├── src/
│   ├── config.py
│   ├── synthetic_data.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── dense_index.py
│   ├── bm25_index.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── ollama_llm.py
│   ├── rag_pipeline.py
│   ├── evaluation.py
│   └── utils.py
├── data/            # generated locally, gitignored
└── outputs/         # generated locally, gitignored
```

## Generated Artifacts

Runtime artifacts are excluded from version control, including:

- `data/`
- `outputs/`
- `*.pkl`
- generated indexes

A clean clone does not include:

- synthetic documents
- chunk files
- BM25 index files
- Qdrant metadata

Data generation, chunking, and index creation are required before query execution.

## Setup

### Prerequisites

- Python 3.10+
- Ollama installed and running
- Docker Desktop or Docker Engine
- Qdrant available through Docker Compose

### 1. Create A Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Start Qdrant

```bash
docker compose up -d
```

Qdrant should be reachable at `http://localhost:6333`.

### 4. Start Ollama And Pull Models

The current repo defaults are aligned with `.env.example` and `src/config.py`:

- LLM: `qwen2.5:3b`
- Embeddings: `qwen3-embedding:0.6b`

```bash
ollama serve
```

```bash
ollama pull qwen2.5:3b
```

```bash
ollama pull qwen3-embedding:0.6b
```

### 5. Optional Environment File

Create `.env` from `.env.example` to override model selection or retrieval settings.

Windows:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

## Execution Flow

The standard execution sequence is:

### Step 1: Generate Synthetic Documents

```bash
python main.py generate-data
```

Outputs:

- `data/raw/synthetic_docs.jsonl`
- `data/eval/test_queries.jsonl`

Smaller sample run:

```bash
python main.py generate-data --num-docs 70 --num-queries 30
```

### Step 2: Chunk Documents

```bash
python main.py chunk
```

Outputs:

- `data/processed/chunks.jsonl`

### Step 3: Build Retrieval Indexes

```bash
python main.py build-indexes
```

This step populates the Qdrant collection `rag_chunks` and writes local metadata under `outputs/indexes/`.

### Step 4: Query via CLI

```bash
python main.py ask "What is hybrid search in RAG?"
```

Verbose retrieval inspection:

```bash
python main.py ask "Why do we need a reranker after retrieval?" -v
```

Reranker-enabled query:

```bash
python main.py ask "Difference between BM25 and vector search?" --use-reranker
```

### Step 5: Launch the UI

```bash
python -m streamlit run app.py
```

If port `8501` is already occupied:

```bash
python -m streamlit run app.py --server.port 8502
```

## Streamlit UI

The Streamlit application exposes four retrieval modes:

- Dense Only
- BM25 Only
- Hybrid
- Hybrid + Reranker

The retrieval flow panel reflects the active pipeline:

- Dense Only: `Dense -> Answer`
- BM25 Only: `BM25 -> Answer`
- Hybrid: `Dense -> BM25 -> RRF -> Answer`
- Hybrid + Reranker: `Dense -> BM25 -> RRF -> Reranker -> Answer`

Additional UI capabilities:

- explicit Search submit button
- stage-by-stage chunk cards
- retrieval source inspection
- reset-to-dense-only control

## Configuration

Default values from `.env.example` and `src/config.py`:

- `OLLAMA_LLM_MODEL=qwen2.5:3b`
- `OLLAMA_EMBED_MODEL=qwen3-embedding:0.6b`
- `QDRANT_COLLECTION_NAME=rag_chunks`
- `HYBRID_METHOD=rrf`
- `HYBRID_ALPHA=0.6`
- `CHUNK_SIZE=700`
- `CHUNK_OVERLAP=120`

## CLI Commands

```bash
python main.py generate-data
python main.py chunk
python main.py build-indexes
python main.py ask "<query>"
python main.py eval
python main.py interactive
```

## Implementation Notes

Core retrieval logic is implemented directly in the repository:

- hybrid fusion in `src/hybrid_search.py`
- reranker behavior in `src/reranker.py`
- pipeline control in `src/rag_pipeline.py`
- explainable flow visualization in `app.py`

This keeps the execution path explicit for debugging, benchmarking, and retrieval-stage comparison.

## V2 Roadmap

V2 is scoped as a set of delivery milestones that move the repository from a local demo into a reusable RAG experimentation baseline while preserving retrieval-stage visibility.

### Milestone 1: Retrieval Core

Primary goal: make the pipeline modular enough to swap retrieval components without rewriting orchestration.

- Introduce pluggable interfaces for dense retrievers, sparse retrievers, fusion policies, and rerankers.
- Support multiple sparse retrieval options and configurable fusion strategies.
- Add metadata-aware filtering and query rewriting for recall-sensitive cases.
- Preserve explicit per-stage outputs for debugging and comparison.

### Milestone 2: Evaluation and Ingestion

Primary goal: turn the repository into a repeatable benchmark harness rather than a synthetic-only demo.

- Extend evaluation with side-by-side mode comparison, latency reporting, throughput reporting, and per-stage failure analysis.
- Add stable benchmark datasets alongside the current synthetic corpus.
- Support file and folder ingestion with configurable chunking policies.
- Add incremental indexing and metadata normalization for non-synthetic corpora.

### Milestone 3: Serving and Observability

Primary goal: make the pipeline usable as a service and inspectable in real workloads.

- Add an API layer for query execution and retrieval inspection.
- Emit structured logs and traceable stage-level run artifacts.
- Add optional caching for embeddings, retrieval results, and reranker outputs.
- Standardize run metadata for reproducible experiments.

### Milestone 4: Experiment Console

Primary goal: evolve the UI from a walkthrough interface into a comparison and debugging surface.

- Add side-by-side mode comparison for dense, BM25, hybrid, and reranked runs.
- Add ranking diffs, chunk provenance inspection, and query replay.
- Export benchmark summaries and retrieval-stage reports.
- Surface latency, candidate counts, and stage drop-off metrics in the UI.

### Milestone 5: Optional Framework Adapters

Primary goal: reduce integration cost without hiding the retrieval mechanics that make the repository useful.

- Add optional LangChain adapters for prompt orchestration and document ingestion.
- Add optional LlamaIndex adapters for index and retriever integration.
- Keep the core execution path framework-light and directly inspectable.

The current codebase remains the V1 baseline: local-first execution, explicit retrieval stages, and minimal orchestration.

## License

This repository now includes the MIT license in the root [LICENSE](LICENSE) file.

## Related Docs

- `QUICKSTART.md` for a faster setup outline
- `DOCKER_SETUP.md` for Qdrant and Docker notes
- `MIGRATION_NOTES.md` for migration details
