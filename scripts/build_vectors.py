"""Считает эмбеддинги для всех чанков корпуса."""
from app.agent import pipeline
from app.rag import vectors


def main() -> None:
    corpus = pipeline.corpus()
    written = vectors.build(corpus.chunks)
    total = len(vectors.load())
    print(f"векторов добавлено: {written}, всего: {total}, чанков: {len(corpus.chunks)}")


if __name__ == "__main__":
    main()
