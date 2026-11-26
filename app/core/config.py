"""Конфигурация проекта. Читает .env без внешних зависимостей."""
from __future__ import annotations

import os
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_env(path: pathlib.Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        # LLM_API_KEY="..." в .env не должен попадать в заголовок вместе с кавычками
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


_load_env(ROOT / ".env")


def _path(name: str, default: str) -> pathlib.Path:
    value = os.getenv(name, default)
    p = pathlib.Path(value)
    return p if p.is_absolute() else (ROOT / p).resolve()


def _int_env(name: str, default: int) -> int:
    """Число из окружения: мусор в .env не должен ронять импорт приложения."""
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        return default


class Settings:
    root = ROOT
    mode = os.getenv("MODE", "local").strip().lower()

    llm_base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    llm_api_key = os.getenv("LLM_API_KEY", "").strip()
    llm_model = os.getenv("LLM_MODEL", "deepseek-v4.1-flash").strip()

    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    embed_provider = os.getenv("EMBED_PROVIDER", "none").strip().lower()
    embed_model = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b").strip()
    hybrid_search = os.getenv("HYBRID_SEARCH", "1").strip().lower() not in (
        "0", "false", "off", "no")
    ocr_provider = os.getenv("OCR_PROVIDER", "none").strip().lower()
    ocr_model = os.getenv("OCR_MODEL", "deepseek-ocr").strip()
    translate_provider = os.getenv("TRANSLATE_PROVIDER", "ollama").strip().lower()
    translate_model = os.getenv("TRANSLATE_MODEL", "gemma4:e4b-mlx").strip()
    vision_provider = os.getenv("VISION_PROVIDER", "none").strip().lower()
    vision_model = os.getenv("VISION_MODEL", "qwen3-vl:2b").strip()

    mock_ml_url = os.getenv("MOCK_ML_URL", "http://127.0.0.1:8000/mock/ml").strip().rstrip("/")
    mock_toir_url = os.getenv("MOCK_TOIR_URL", "http://127.0.0.1:8000/mock/toir").strip().rstrip("/")
    manuals_dir = os.getenv("MANUALS_DIR", "").strip()

    data_dir = _path("DATA_DIR", "./data")
    log_dir = _path("LOG_DIR", "./logs")

    daily_token_cap = _int_env("DAILY_TOKEN_CAP", 20000)
    ip_rate_limit = _int_env("IP_RATE_LIMIT_PER_HOUR", 30)
    max_upload_mb = _int_env("MAX_UPLOAD_MB", 25)
    session_secret = os.getenv("SESSION_SECRET", "change-me")

    tariffs_path = root / "config" / "tariffs.yaml"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def knowledge_dir(self) -> pathlib.Path:
        return self.data_dir / "knowledge"

    @property
    def cache_dir(self) -> pathlib.Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.log_dir, self.knowledge_dir, self.cache_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
