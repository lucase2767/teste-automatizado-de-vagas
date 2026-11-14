"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # LLM: any OpenAI-compatible endpoint (Ollama, vLLM, hosted providers).
    # With no base URL the pipeline runs in heuristic mode, with no LLM calls.
    llm_base_url: str | None = None
    llm_api_key: str = ""
    llm_model: str = ""
    llm_critic: bool = True  # semantic critic on top of the deterministic citation check
    llm_temperature: float = 0.0
    llm_top_p: float | None = None
    llm_presence_penalty: float | None = None
    llm_max_tokens: int | None = 2048  # caps a runaway generation
    llm_prompt_suffix: str = ""  # e.g. "/no_think" to turn off Qwen3 reasoning
    # Critic. Empty = the generator's model reviews its own work. Set CRITIC_MODEL to use
    # another model; with no CRITIC_BASE_URL it is served by the same endpoint as the LLM.
    critic_base_url: str | None = None
    critic_api_key: str = ""
    critic_model: str = ""
    critic_price_in_per_mtok: float = 0.0
    critic_price_out_per_mtok: float = 0.0
    critic_temperature: float = 0.0
    critic_reasoning_effort: str | None = None  # e.g. "low" for reasoning models
    critic_max_tokens: int | None = None  # unset: reasoning tokens may count against it
    critic_json_mode: str = "json_object"  # or "none"
    llm_json_mode: str = "json_object"
    # Requirements per generator call; smaller batches are easier for small models.
    assess_batch_size: int = 3
    # Embeddings: OpenAI-compatible /embeddings. Without it, a local hashing embedder is used.
    embed_base_url: str | None = None
    embed_model: str = ""
    # Retrieval. Defaults are the best configuration in reports/retrieval_eval.md with bge-m3:
    # bullet chunks, dense search. 6 chunks of ~95 characters match the 600-character budget
    # that the evaluation measures.
    chunker: str = "bullet"
    retriever: str = "dense"
    top_k: int = 6
    chunk_heading: bool = True  # index chunks together with their section heading
    clean_query: bool = False  # strip requirement boilerplate before searching
    # Agent loop
    max_critic_rounds: int = 2
    # Observability
    trace_path: str | None = None
    price_in_per_mtok: float = 0.0  # USD per 1M prompt tokens
    price_out_per_mtok: float = 0.0  # USD per 1M completion tokens


def _flag(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _optional_float(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


def read_dotenv(path: str | Path = ".env") -> dict[str, str]:
    """Parse KEY=VALUE lines from a .env file in the working directory, if there is one."""
    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()  # trailing comment
        values[key.strip()] = value
    return values


def load_settings(dotenv_path: str | Path = ".env") -> Settings:
    """Settings from the environment, falling back to a .env file. Real variables win."""
    env = {**read_dotenv(dotenv_path), **os.environ}
    return Settings(
        llm_base_url=env.get("LLM_BASE_URL") or None,
        llm_api_key=env.get("LLM_API_KEY", ""),
        llm_model=env.get("LLM_MODEL", ""),
        llm_critic=_flag(env.get("LLM_CRITIC"), True),
        critic_base_url=env.get("CRITIC_BASE_URL") or None,
        critic_api_key=env.get("CRITIC_API_KEY", ""),
        critic_model=env.get("CRITIC_MODEL", ""),
        critic_price_in_per_mtok=float(env.get("CRITIC_PRICE_IN_PER_MTOK") or 0),
        critic_price_out_per_mtok=float(env.get("CRITIC_PRICE_OUT_PER_MTOK") or 0),
        critic_temperature=float(env.get("CRITIC_TEMPERATURE") or 0),
        critic_reasoning_effort=env.get("CRITIC_REASONING_EFFORT") or None,
        critic_max_tokens=int(env["CRITIC_MAX_TOKENS"]) if env.get("CRITIC_MAX_TOKENS") else None,
        critic_json_mode=env.get("CRITIC_JSON_MODE") or "json_object",
        llm_json_mode=env.get("LLM_JSON_MODE") or "json_object",
        llm_temperature=float(env.get("LLM_TEMPERATURE") or 0),
        llm_top_p=_optional_float(env.get("LLM_TOP_P")),
        llm_presence_penalty=_optional_float(env.get("LLM_PRESENCE_PENALTY")),
        llm_max_tokens=int(env.get("LLM_MAX_TOKENS") or 2048) or None,
        llm_prompt_suffix=env.get("LLM_PROMPT_SUFFIX", ""),
        assess_batch_size=max(1, int(env.get("ASSESS_BATCH_SIZE") or 3)),
        embed_base_url=env.get("EMBED_BASE_URL") or None,
        embed_model=env.get("EMBED_MODEL", ""),
        chunker=env.get("CHUNKER", "bullet"),
        retriever=env.get("RETRIEVER", "dense"),
        top_k=int(env.get("TOP_K", "6")),
        chunk_heading=_flag(env.get("CHUNK_HEADING"), True),
        clean_query=_flag(env.get("CLEAN_QUERY"), False),
        max_critic_rounds=int(env.get("MAX_CRITIC_ROUNDS", "2")),
        trace_path=env.get("TRACE_PATH") or None,
        price_in_per_mtok=float(env.get("PRICE_IN_PER_MTOK", "0")),
        price_out_per_mtok=float(env.get("PRICE_OUT_PER_MTOK", "0")),
    )
