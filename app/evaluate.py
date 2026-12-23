"""Measure search quality: python -m app.evaluate

For each test question, find how high the first correct chunk is ranked.
"""

from pathlib import Path

import yaml
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from app import config

BASE_URL = "https://kubernetes.io/docs/concepts/"
DEPTH = 30  # how far down the results to look


def is_match(url: str, expected: str) -> bool:
    target = BASE_URL + expected
    return url.startswith(target) if target.endswith("/") else url == target


def first_match(urls: list[str], expected: list[str]) -> int | None:
    """Position of the first correct result, counting from 1."""
    for rank, url in enumerate(urls, start=1):
        if any(is_match(url, item) for item in expected):
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    found = [rank for rank in ranks if rank]
    return {
        "hit_top_k": sum(rank <= config.TOP_K for rank in found) / len(ranks),
        "hit_depth": len(found) / len(ranks),
        "mrr": sum(1 / rank for rank in found) / len(ranks),
    }


def main() -> None:
    cases = yaml.safe_load(Path(__file__).with_name("eval_questions.yaml").read_text())
    model = TextEmbedding(config.EMBED_MODEL, cache_dir=config.EMBED_CACHE)
    client = QdrantClient(url=config.QDRANT_URL, timeout=30)

    ranks = []
    for case in cases:
        vector = next(iter(model.query_embed(case["question"])))
        hits = client.query_points(
            config.COLLECTION, query=vector.tolist(), limit=DEPTH, with_payload=["url"]
        ).points
        rank = first_match([hit.payload["url"] for hit in hits], case["expect"])
        ranks.append(rank)
        print(f"{rank or '-':>4}  {case['question']}")

    scores = summarize(ranks)
    print(f"\nQuestions:           {len(cases)}")
    print(f"Found in top {config.TOP_K}:      {scores['hit_top_k']:.0%}")
    print(f"Found in top {DEPTH}:     {scores['hit_depth']:.0%}")
    print(f"Mean reciprocal rank: {scores['mrr']:.2f}")


if __name__ == "__main__":
    main()
