<p align="center">
  <img src="assets/logo.svg" alt="Hybrid RAG with Reranker logo" width="900" />
</p>

<h1 align="center">Hybrid RAG with Reranker</h1>

<p align="center">
  A local RAG playground for dense retrieval, BM25, hybrid fusion, reranking, and explainable retrieval flow visualization.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-22C55E" alt="MIT License" />
  <img src="https://img.shields.io/badge/Local-Ollama-111827" alt="Local Ollama" />
  <img src="https://img.shields.io/badge/Vector%20DB-Qdrant-C026D3" alt="Qdrant" />
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#run-flow">Run Flow</a> •
  <a href="#streamlit-ui">Streamlit UI</a> •
  <a href="#license">License</a> •
  <a href="#push-to-github">Push To GitHub</a>
</p>

## Overview

This repository is a practical local RAG lab built around:

- Dense retrieval with Qdrant and Ollama embeddings
- Sparse retrieval with BM25
- Hybrid fusion with RRF and weighted score fusion
- Optional cross-encoder reranking
- Local answer generation with Ollama
- Streamlit visualization of retrieval stages

The codebase is intentionally explicit. It keeps the retrieval stages visible and debuggable instead of hiding them behind a large orchestration framework.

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

## Why This Repo Starts Empty After Clone

This repo ignores generated assets in `.gitignore`, including:

- `data/`
- `outputs/`
- `*.pkl`
- generated indexes

That means a fresh clone does not contain:

- synthetic documents
- chunk files
- BM25 index files
- Qdrant metadata

You must generate them locally before asking questions or opening the app.

## Quick Start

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

Create `.env` from `.env.example` if you want to override models or retrieval settings.

Windows:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

## Run Flow

This is the actual startup order for a clean clone.

### Step 1: Generate Synthetic Documents

```bash
python main.py generate-data
```

Creates:

- `data/raw/synthetic_docs.jsonl`
- `data/eval/test_queries.jsonl`

For a smaller quick demo:

```bash
python main.py generate-data --num-docs 70 --num-queries 30
```

### Step 2: Chunk Documents

```bash
python main.py chunk
```

Creates:

- `data/processed/chunks.jsonl`

### Step 3: Build Retrieval Indexes

```bash
python main.py build-indexes
```

This populates the Qdrant collection `rag_chunks` and writes local metadata under `outputs/indexes/`.

### Step 4: Ask Through The CLI

```bash
python main.py ask "What is hybrid search in RAG?"
```

Verbose mode shows intermediate retrieval:

```bash
python main.py ask "Why do we need a reranker after retrieval?" -v
```

Reranker-enabled query:

```bash
python main.py ask "Difference between BM25 and vector search?" --use-reranker
```

### Step 5: Launch The UI

```bash
python -m streamlit run app.py
```

If port `8501` is already occupied:

```bash
python -m streamlit run app.py --server.port 8502
```

## Streamlit UI

The UI supports four retrieval modes:

- Dense Only
- BM25 Only
- Hybrid
- Hybrid + Reranker

The retrieval flow panel changes by mode:

- Dense Only: `Dense -> Answer`
- BM25 Only: `BM25 -> Answer`
- Hybrid: `Dense -> BM25 -> RRF -> Answer`
- Hybrid + Reranker: `Dense -> BM25 -> RRF -> Reranker -> Answer`

The app also includes:

- explicit Search submit button
- stage-by-stage chunk cards
- retrieval source inspection
- reset-to-dense-only control

## Current Models And Defaults

From `.env.example` and `src/config.py`:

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
python main.py ask "your question"
python main.py eval
python main.py interactive
```

## Why Some Logic Is Manual

This repo intentionally keeps some retrieval logic explicit:

- hybrid fusion in `src/hybrid_search.py`
- reranker behavior in `src/reranker.py`
- pipeline control in `src/rag_pipeline.py`
- explainable flow visualization in `app.py`

That is useful for debugging, teaching, and showing exactly what each stage does.

## Push To GitHub

If this is your first push to a personal GitHub repository:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

If the repository already exists locally and just needs a remote:

```bash
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Because generated files are gitignored, your push will contain code and docs, not local indexes or generated data.

## License

This repository now includes the MIT license in the root [LICENSE](LICENSE) file.

## Related Docs

- `QUICKSTART.md` for a faster setup outline
- `DOCKER_SETUP.md` for Qdrant and Docker notes
- `MIGRATION_NOTES.md` for migration details

## Next Evolution

Suggested project plan:

- V1: keep the current explicit custom pipeline
- V2: add pluggable retrievers, fusion strategies, rerankers, and optional LangChain adapters

That keeps this repo explainable today while making it extensible later.
