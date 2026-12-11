"""Settings, read from .env / the environment. See .env.example for what each one means."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
# Model downloads stay inside the project unless HF_HOME says otherwise.
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ.get("DATABASE_URL", "")

    # The same model must embed the articles and the questions.
    embed_model: str = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
    embed_dim: int = _int("EMBED_DIM", 1024)
    embed_query_prefix: str = os.environ.get("EMBED_QUERY_PREFIX", "")
    embed_max_seq_length: int = _int("EMBED_MAX_SEQ_LENGTH", 2048)
    embed_batch_size: int = _int("EMBED_BATCH_SIZE", 32)
    embed_max_wait_ms: int = _int("EMBED_MAX_WAIT_MS", 20)

    search_mode: str = os.environ.get("SEARCH_MODE", "vector")  # vector | keyword | hybrid
    top_k: int = _int("TOP_K", 6)
    search_candidates: int = _int("SEARCH_CANDIDATES", 30)
    keyword_weight: float = float(os.environ.get("KEYWORD_WEIGHT", "1.0"))
    neighbor_top_n: int = _int("NEIGHBOR_TOP_N", 2)  # best N results also send their adjacent chunks

    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_base_url: str | None = os.environ.get("OPENAI_BASE_URL") or None
    llm_model: str = os.environ.get("LLM_MODEL", "gpt-6-luna")
    # Empty = use the model's default; some newer models reject this setting.
    llm_temperature: float | None = float(os.environ["LLM_TEMPERATURE"]) if os.environ.get("LLM_TEMPERATURE") else None
    max_parallel_answers: int = _int("MAX_PARALLEL_ANSWERS", 10)
    context_turns: int = _int("CONTEXT_TURNS", 4)  # earlier Q&A pairs used for follow-up questions
    followup_suggestions: int = _int("FOLLOWUP_SUGGESTIONS", 2)  # 0 = off, saves one small call
    answer_timeout_seconds: int = _int("ANSWER_TIMEOUT_SECONDS", 90)

    max_questions: int = _int("MAX_QUESTIONS", 10)
    max_question_chars: int = _int("MAX_QUESTION_CHARS", 1000)
    daily_question_limit: int = _int("DAILY_QUESTION_LIMIT", 25)
    global_daily_question_limit: int = _int("GLOBAL_DAILY_QUESTION_LIMIT", 1000)

    # JSON test API (/v1). No keys = the /v1 endpoints refuse every request.
    api_keys: tuple[str, ...] = tuple(k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip())
    api_batches_per_minute: int = _int("API_BATCHES_PER_MINUTE", 60)
    api_daily_question_limit: int = _int("API_DAILY_QUESTION_LIMIT", 2000)  # per key; separate from the chat
    api_max_question_chars: int = _int("API_MAX_QUESTION_CHARS", 2000)
    batch_sync_seconds: int = _int("BATCH_SYNC_SECONDS", 120)  # longer batches answer 202 and finish later
    batch_retention_days: int = _int("BATCH_RETENTION_DAYS", 30)
    # What the index was built from (reported in every /v1 answer so test runs can be compared).
    lex_snapshot_date: str = os.environ.get("LEX_SNAPSHOT_DATE", "2026-06")


# Pinned dataset version: chunk ids depend on its row order.
DATASET = "sukhrobnurali/uzbek-legal-corpus"
DATASET_REVISION = "c69bbd5e1d645084194696d77f46607aa8d51a9f"
PIPELINE_VERSION = "0.5.0"


settings = Settings()
