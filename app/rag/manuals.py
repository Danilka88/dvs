"""Поиск по реальным руководствам: чанки с двигателем и страницей PDF."""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from app.core.config import settings

_TOKEN = re.compile(r"[a-zа-яё0-9]+(?:[.\-][a-zа-яё0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class ManualIndex:
    def __init__(self) -> None:
        self.path = settings.knowledge_dir / "manuals.jsonl"
        self.chunks: list[dict] = []
        self.df: Counter = Counter()
        self.avg_len = 1.0
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunk["_tokens"] = tokenize(chunk.get("text", ""))
            if not chunk["_tokens"]:
                continue
            self.chunks.append(chunk)
            for token in set(chunk["_tokens"]):
                self.df[token] += 1
        if self.chunks:
            self.avg_len = sum(len(c["_tokens"]) for c in self.chunks) / len(self.chunks)

    def reload(self) -> None:
        self.chunks, self.df, self.avg_len = [], Counter(), 1.0
        self._load()

    def stats(self) -> dict:
        manuals = {c["manual_id"] for c in self.chunks}
        pages = sorted({(c["manual_id"], c["pdf_page"]) for c in self.chunks})
        return {"chunks": len(self.chunks), "manuals": len(manuals), "pages": len(pages)}

    def search(self, engine: str, query: str, top_k: int = 8) -> list[dict]:
        tokens = tokenize(query)
        if not tokens or not self.chunks:
            return []
        subset = [c for c in self.chunks
                  if c.get("engine") == engine or engine in c.get("engines", [])]
        if not subset:
            return []
        n = len(subset)
        df = Counter()
        for chunk in subset:
            for token in set(chunk["_tokens"]):
                df[token] += 1
        avg = sum(len(c["_tokens"]) for c in subset) / n or 1.0
        k1, b = 1.5, 0.75
        scored = []
        for chunk in subset:
            tf = Counter(chunk["_tokens"])
            score = 0.0
            for token in tokens:
                if token not in tf:
                    continue
                idf = math.log(1 + (n - df[token] + 0.5) / (df[token] + 0.5))
                freq = tf[token]
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(chunk["_tokens"]) / avg))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        result = []
        for score, chunk in scored[:top_k]:
            item = dict(chunk)
            item.pop("_tokens", None)
            item["score"] = round(score, 3)
            result.append(item)
        return result

    def page(self, manual_id: str, page: int) -> list[dict]:
        return [c for c in self.chunks if c["manual_id"] == manual_id and c["pdf_page"] == page]


index = ManualIndex()
