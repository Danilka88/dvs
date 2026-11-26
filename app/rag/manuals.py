"""Поиск по реальным руководствам: чанки с двигателем и страницей PDF."""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from app.core.config import settings
from app.rag import translation

_TOKEN = re.compile(r"[a-zа-яё0-9]+(?:[.\-][a-zа-яё0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bm25_scores(subset: list[dict], tokens: list[str], vehicle_id: str) -> list[tuple[float, dict]]:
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
            if vehicle_id and chunk.get("vehicle_id") == vehicle_id:
                score += 6.0
            scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def _hybrid_results(subset: list[dict], query: str,
                    scored: list[tuple[float, dict]], top_k: int) -> list[dict]:
    from app.rag import vectors

    vector_hits = vectors.search(query, subset, top_k=30)
    if not vector_hits:
        return []
    by_id = {chunk["chunk_id"]: (score, chunk) for score, chunk in scored}
    subset_by_id = {chunk["chunk_id"]: chunk for chunk in subset}
    for cid, _ in vector_hits:
        if cid not in by_id and cid in subset_by_id:
            by_id[cid] = (0.0, subset_by_id[cid])
    fused = vectors.fuse(
        [{"chunk_id": chunk["chunk_id"]} for _, chunk in scored[:30]], vector_hits)
    vector_ids = {cid for cid, _ in vector_hits}
    ordered = sorted((cid for cid in fused if cid in by_id),
                     key=lambda cid: fused[cid], reverse=True)[:top_k]
    result = []
    for cid in ordered:
        bm25_score, chunk = by_id[cid]
        item = dict(chunk)
        item.pop("_tokens", None)
        item["bm25_score"] = round(bm25_score, 3)
        item["vector_match"] = cid in vector_ids
        item["fusion_score"] = round(fused[cid], 6)
        item["score"] = round(bm25_score if bm25_score else fused[cid] * 1000, 3)
        result.append(item)
    return result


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
            translation.attach([chunk])
            indexed_text = chunk.get("text", "")
            if chunk.get("text_translated"):
                indexed_text += " " + chunk["text_translated"]
            chunk["_tokens"] = tokenize(indexed_text)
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
        # документы, загруженные в карточки машин, не считаются руководствами
        manuals = {c["manual_id"] for c in self.chunks if not c.get("vehicle_id")}
        pages = sorted({(c["manual_id"], c["pdf_page"]) for c in self.chunks
                        if not c.get("vehicle_id")})
        chunks = sum(1 for c in self.chunks if not c.get("vehicle_id"))
        ocr_pages = sorted({(c["manual_id"], c["pdf_page"]) for c in self.chunks
                            if not c.get("vehicle_id") and c.get("ocr")})
        ocr_chunks = sum(1 for c in self.chunks
                         if not c.get("vehicle_id") and c.get("ocr"))
        translated = sum(1 for c in self.chunks
                         if not c.get("vehicle_id") and c.get("translated"))
        return {"chunks": chunks, "manuals": len(manuals), "pages": len(pages),
                "ocr_pages": len(ocr_pages), "ocr_chunks": ocr_chunks,
                "translated_chunks": translated}

    def catalog(self) -> list[dict]:
        """Список руководств из самого индекса: работает и без строк в таблице manuals."""
        items: dict[str, dict] = {}
        for chunk in self.chunks:
            if chunk.get("vehicle_id"):
                continue  # загруженные документы машин живут в карточке машины, не в каталоге руководств
            manual_id = chunk["manual_id"]
            item = items.setdefault(manual_id, {
                "id": manual_id,
                "designation": chunk["manual"],
                "title": chunk["title"],
                "engines": list(chunk.get("engines") or []),
                "pages": 0,
                "chunks": 0,
            })
            item["pages"] = max(item["pages"], chunk["pdf_page"])
            item["chunks"] += 1
        return sorted(items.values(), key=lambda item: item["title"])

    def search(self, engine: str, query: str, top_k: int = 8, vehicle_id: str = "",
               only_vehicle: str = "") -> list[dict]:
        tokens = tokenize(query)
        if not tokens or not self.chunks:
            return []
        subset = [c for c in self.chunks
                  if (c.get("engine") == engine or engine in c.get("engines", []))
                  and (not only_vehicle or c.get("vehicle_id") == only_vehicle)]
        if not subset:
            return []
        scored = _bm25_scores(subset, tokens, vehicle_id)
        if settings.hybrid_search and scored:
            hybrid = _hybrid_results(subset, query, scored, top_k)
            if hybrid:
                return hybrid
        result = []
        for score, chunk in scored[:top_k]:
            item = dict(chunk)
            item.pop("_tokens", None)
            item["score"] = round(score, 3)
            result.append(item)
        return result

    def page(self, manual_id: str, page: int) -> list[dict]:
        # копии: вызывающий код не должен менять общий индекс
        result = []
        for chunk in self.chunks:
            if chunk["manual_id"] == manual_id and chunk["pdf_page"] == page:
                item = dict(chunk)
                item.pop("_tokens", None)
                result.append(item)
        return result


index = ManualIndex()
