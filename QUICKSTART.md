# Quick Start Guide

## Fastest Path To A Working Local Demo

### 1. Start Qdrant

```bash
docker compose up -d
```

### 2. Start Ollama and Pull Models

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull qwen3-embedding:0.6b
```

### 3. Install Python Dependencies

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

### 4. Generate Data and Build Indexes

```bash
python main.py generate-data --num-docs 70 --num-queries 30
```

```bash
python main.py chunk
```

```bash
python main.py build-indexes
```

### 5. Run The UI

```bash
python -m streamlit run app.py
```

If `8501` is busy:

```bash
python -m streamlit run app.py --server.port 8502
```

### 6. Or Use The CLI

```bash
python main.py ask "What is hybrid search in RAG?"
```

```bash
python main.py ask "Why do we need a reranker?" --use-reranker -v
```

## Common Problems

### Indexes not found

```bash
python main.py generate-data
python main.py chunk
python main.py build-indexes
```

### Ollama not reachable

```bash
ollama serve
```

### Embedding model missing

```bash
ollama pull qwen3-embedding:0.6b
```

### Qdrant not reachable

```bash
docker compose up -d
```

For the full walkthrough, see [README.md](README.md).
