"""Search the docs from the terminal: python -m app.search "your question"."""

import sys

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from app import config


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit('Usage: python -m app.search "your question"')

    model = TextEmbedding(config.EMBED_MODEL, cache_dir=config.EMBED_CACHE)
    vector = next(iter(model.query_embed(question)))

    client = QdrantClient(url=config.QDRANT_URL, timeout=30)
    hits = client.query_points(config.COLLECTION, query=vector.tolist(), limit=3).points
    for rank, hit in enumerate(hits, start=1):
        data = hit.payload
        where = " > ".join(filter(None, [data["title"], data["section"]]))
        preview = " ".join(data["text"].split())[:200]
        print(f"\n{rank}. {where}  (score {hit.score:.3f})")
        print(f"   {data['url']}")
        print(f"   {preview}...")


if __name__ == "__main__":
    main()
