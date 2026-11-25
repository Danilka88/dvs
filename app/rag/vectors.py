"""Векторный слой: эмбеддинги чанков и запросов, косинус, слияние с BM25."""
from __future__ import annotations

import json
import math
import pathlib

from app.core.config import settings
from app.llm import adapter


def path() -> pathlib.Path:
    return settings.knowledge_dir / "vectors.jsonl"


def load() -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    p = path()
    if not p.exists():
        return result
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            result[item["chunk_id"]] = item["v"]
        except (json.JSONDecodeError, KeyError):
            continue
    return result


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def build(chunks: list[dict], force: bool = False) -> int:
    """Считает эмбеддинги для чанков и сохраняет в vectors.jsonl."""
    existing = {} if force else load()
    written = 0
    with open(path(), "a", encoding="utf-8") as fh:
        for chunk in chunks:
            cid = chunk["chunk_id"]
            if cid in existing:
                continue
            vector = adapter.embed(chunk.get("text", ""))
            if not vector:
                continue
            fh.write(json.dumps({"chunk_id": cid, "v": vector}, ensure_ascii=False) + "\n")
            written += 1
    return written


def search(query: str, chunks: list[dict], top_k: int = 20) -> list[tuple[str, float]]:
    from app.core.config import settings
    if settings.mode == "hosted":
        return []
    vectors = load()
    if not vectors:
        return []
    q = adapter.embed(query)
    if not q:
        return []
    scored = []
    for chunk in chunks:
        v = vectors.get(chunk["chunk_id"])
        if not v:
            continue
        score = cosine(q, v)
        if score > 0:
            scored.append((chunk["chunk_id"], score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def fuse(bm25: list[dict], vector: list[tuple[str, float]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: объединяет два ранжирования без сравнения шкал."""
    scores: dict[str, float] = {}
    for rank, item in enumerate(bm25, start=1):
        scores[item["chunk_id"]] = scores.get(item["chunk_id"], 0.0) + 1.0 / (k + rank)
    for rank, (cid, _score) in enumerate(vector, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores
