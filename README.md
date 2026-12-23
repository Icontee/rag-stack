# One-Command RAG Stack

Ask questions about the Kubernetes docs and get answers with citations.

**Status:** in progress.

## Stack

- FastAPI: question endpoint
- Qdrant: vector search
- Ollama: local model, free to run
- Claude API: optional alternative model

## Run

```
docker compose up -d --build
docker compose run --rm tools python -m app.ingest
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How does a liveness probe work?"}'
```

The second command loads the Kubernetes concept pages into Qdrant. The third asks a question.
The interactive API docs are at http://localhost:8000/docs.

Measure search quality with `docker compose run --rm tools python -m app.evaluate`.

Run the tests with `docker compose run --rm tools python -m unittest`.

The Qdrant dashboard is at http://localhost:6333/dashboard.

## Known limitation

Search can miss a section when a question uses different words from the docs. For example,
asking how to stop a pod being killed while it starts up doesn't find "Startup probe".
`app/evaluate.py` measures this on 20 questions, as a baseline for improving search.

## Data

The documents come from the [Kubernetes website](https://github.com/kubernetes/website),
by The Kubernetes Authors, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are cleaned and split into
chunks before they are stored.
