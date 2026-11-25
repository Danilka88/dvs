"""BM25-поиск по корпусу. Только стандартная библиотека."""
from __future__ import annotations

import json
import math
import pathlib
import re
from collections import Counter

from app.core.config import settings

_TOKEN = re.compile(r"[a-zа-яё0-9]+(?:[.\-][a-zа-яё0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Corpus:
    def __init__(self, path: pathlib.Path | None = None) -> None:
        self.path = path or (settings.knowledge_dir / "index.jsonl")
        self.chunks: list[dict] = []
        self.df: Counter = Counter()
        self.avg_len = 0.0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            content = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except ValueError:
                continue  # битая строка индекса не должна ронять весь поиск
            if not isinstance(chunk, dict) or not chunk.get("chunk_id"):
                continue
            chunk["_tokens"] = tokenize(chunk.get("text") or "")
            self.chunks.append(chunk)
            for token in set(chunk["_tokens"]):
                self.df[token] += 1
        if self.chunks:
            self.avg_len = sum(len(c["_tokens"]) for c in self.chunks) / len(self.chunks)

    def by_id(self, chunk_id: str) -> dict | None:
        for c in self.chunks:
            if c["chunk_id"] == chunk_id:
                return c
        return None

    def search(self, query: str, scope: str | None = None, top_k: int = 20) -> list[dict]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        n = len(self.chunks)
        avg_len = self.avg_len or 1.0
        k1, b = 1.5, 0.75
        scored = []
        for chunk in self.chunks:
            if scope and not (chunk.get("scope") == scope or chunk.get("scope", "").startswith(scope)):
                continue
            tokens = chunk["_tokens"]
            if not tokens:
                continue
            tf = Counter(tokens)
            score = 0.0
            for token in q_tokens:
                if token not in tf:
                    continue
                idf = math.log(1 + (n - self.df[token] + 0.5) / (self.df[token] + 0.5))
                freq = tf[token]
                denom = freq + k1 * (1 - b + b * len(tokens) / avg_len)
                score += idf * freq * (k1 + 1) / denom
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        bm25_hits = [c for _, c in scored[:top_k]]

        try:
            from app.rag import vectors
            scope_chunks = [c for c in self.chunks
                            if not scope or c.get("scope") == scope or c.get("scope", "").startswith(scope)]
            vector_hits = vectors.search(query, scope_chunks, top_k=top_k)
        except Exception:
            vector_hits = []
        if not vector_hits:
            return self._pack([(s, c) for s, c in scored[:top_k]])

        fused = vectors.fuse(bm25_hits, vector_hits)
        by_id = {c["chunk_id"]: c for c in scope_chunks}
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        result = []
        for cid, fused_score in ordered:
            chunk = by_id.get(cid)
            if not chunk:
                continue
            item = dict(chunk)
            item.pop("_tokens", None)
            item["score"] = round(fused_score * 100, 2)
            item["bm25_only"] = cid not in {vh[0] for vh in vector_hits}
            result.append(item)
        return result

    @staticmethod
    def _pack(pairs):
        result = []
        for score, chunk in pairs:
            item = dict(chunk)
            item.pop("_tokens", None)
            item["score"] = round(score, 4)
            result.append(item)
        return result
