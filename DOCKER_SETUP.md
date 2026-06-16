# Docker Setup Guide

## Qdrant Service Used By This Repo

The repository ships with [docker-compose.yml](docker-compose.yml) for one local Qdrant instance:

- container name: `rag_qdrant`
- REST port: `6333`
- gRPC port: `6334`
- persistent Docker volume: `qdrant_storage`

## Start Qdrant

```bash
docker compose up -d
```

## Check That It Is Running

```bash
docker ps
```

```bash
curl http://localhost:6333/
```

Dashboard:

`http://localhost:6333/dashboard`

## View Logs

```bash
docker compose logs -f qdrant
```

## Stop Qdrant

```bash
docker compose down
```

## Remove Qdrant Data Completely

```bash
docker compose down -v
```

After a full reset, rebuild indexes:

```bash
python main.py build-indexes
```

## Full Local Stack Order

1. `docker compose up -d`
2. `ollama serve`
3. `ollama pull qwen2.5:3b`
4. `ollama pull qwen3-embedding:0.6b`
5. `python main.py generate-data`
6. `python main.py chunk`
7. `python main.py build-indexes`

## Common Issues

### Port 6333 already in use

```bash
netstat -ano | findstr :6333
```

Then either stop the conflicting process or change the published port in [docker-compose.yml](docker-compose.yml).

### Qdrant unavailable from the app

```bash
docker compose up -d
docker compose logs qdrant
```

### You reset Docker volumes and the app says indexes are missing

That is expected. The vectors are gone, so run:

```bash
python main.py build-indexes
```
