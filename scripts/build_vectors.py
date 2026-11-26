"""Считает эмбеддинги для чанков основного контура v6."""
from __future__ import annotations

import argparse

from app.agent import pipeline
from app.rag import vectors


def main() -> int:
    parser = argparse.ArgumentParser(description="Эмбеддинги для BM25+вектор")
    parser.add_argument("--legacy", action="store_true", help="старый корпус pipeline")
    parser.add_argument("--force", action="store_true", help="пересчитать всё")
    args = parser.parse_args()

    if args.legacy:
        chunks = pipeline.corpus().chunks
        label = "legacy"
    else:
        from app.rag.manuals import index
        chunks = index.chunks
        label = "manuals"
    if not chunks:
        print(f"{label}: нет чанков")
        return 1
    written = vectors.build(chunks, force=args.force)
    total = len(vectors.load())
    print(f"{label}: добавлено {written}, всего векторов {total}, чанков {len(chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
