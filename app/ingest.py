"""Load the Kubernetes docs into Qdrant: download, split, embed, store."""

import tempfile
import time
import uuid
from itertools import batched
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from app import config
from app.docs import Chunk, download, load_chunks


def chunk_id(chunk: Chunk) -> str:
    """The same chunk always gets the same ID, so a rerun updates it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.url}|{chunk.section}|{chunk.part}"))


def main() -> None:
    started = time.perf_counter()
    client = QdrantClient(url=config.QDRANT_URL, timeout=60)

    print(f"1/3 Downloading docs at commit {config.DOCS_REF[:7]}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "website"
        download(config.DOCS_REPO, config.DOCS_REF, root)
        chunks = load_chunks(root)
    if not chunks:
        raise SystemExit("No chunks were made. Check DOCS_REF.")
    print(f"    {len(chunks)} chunks", flush=True)

    print(f"2/3 Loading embedding model {config.EMBED_MODEL}", flush=True)
    model = TextEmbedding(config.EMBED_MODEL, cache_dir=config.EMBED_CACHE)

    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            config.COLLECTION,
            vectors_config=models.VectorParams(
                size=model.embedding_size, distance=models.Distance.COSINE
            ),
        )

    print("3/3 Embedding and storing", flush=True)
    run_id, done = uuid.uuid4().hex, 0
    for batch in batched(chunks, config.EMBED_BATCH):
        vectors = model.passage_embed(
            [c.embed_text for c in batch], batch_size=config.EMBED_BATCH
        )
        client.upsert(
            config.COLLECTION,
            wait=True,
            points=[
                models.PointStruct(
                    id=chunk_id(c),
                    vector=vector.tolist(),
                    payload={
                        "title": c.title,
                        "section": c.section,
                        "url": c.url,
                        "text": c.text,
                        "docs_ref": config.DOCS_REF,
                        "run_id": run_id,
                    },
                )
                for c, vector in zip(batch, vectors, strict=True)
            ],
        )
        done += len(batch)
        if done % (config.EMBED_BATCH * 10) == 0 or done == len(chunks):
            print(f"    {done}/{len(chunks)}", flush=True)

    # Remove chunks left over from an earlier run with different docs.
    client.delete(
        config.COLLECTION,
        wait=True,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="run_id", match=models.MatchValue(value=run_id)
                    )
                ]
            )
        ),
    )

    total = client.count(config.COLLECTION, exact=True).count
    print(f"Done: {total} chunks in Qdrant, {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
