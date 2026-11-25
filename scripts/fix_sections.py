"""Восстанавливает заголовки разделов для уже загруженных документов."""
import json

from app.core.config import settings


def main() -> None:
    path = settings.knowledge_dir / "index.jsonl"
    if not path.exists():
        return
    rows = []
    changed = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        chunk = json.loads(raw)
        if chunk.get("section", "").startswith("стр. "):
            first = next((l.strip() for l in chunk.get("text", "").splitlines() if l.strip()), "")
            if first:
                chunk["section"] = first[:80]
                changed += 1
        rows.append(chunk)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"обновлено разделов: {changed}")


if __name__ == "__main__":
    main()
