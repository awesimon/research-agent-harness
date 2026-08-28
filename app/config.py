from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_SKILLS_PATH = Path(__file__).resolve().parent / "builtin_skills"


def load_env_file(path: Path | None = None) -> None:
    """Load a tiny .env subset without overriding the process environment."""

    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_api_style: str
    llm_auth_mode: str
    llm_timeout_seconds: float
    max_agent_turns: int
    max_tool_calls: int
    max_retrieval_rounds: int
    max_parallel_tools: int
    tool_timeout_seconds: float
    database_path: Path
    skills_path: Path
    ncbi_email: str
    ncbi_api_key: str | None
    arxiv_contact_email: str
    history_turns: int = 6
    history_compression_enabled: bool = False
    history_compression_threshold: float = 0.8
    context_window_tokens: int = 32768
    knowledge_storage_path: Path = PROJECT_ROOT / "data" / "knowledge"
    knowledge_max_file_size: int = 25 * 1024 * 1024
    embedding_model: str = "local-hash-256"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    ocr_languages: str = "chi_sim+jpn+eng"
    ocr_mode: str = "force"
    # Skill scripts are isolated by Docker by default. ``unsafe-local`` is an
    # explicit development/test escape hatch and never an automatic fallback.
    skill_sandbox_backend: str = "docker"
    skill_sandbox_image: str = "agentic-rag-skill-sandbox:latest"
    skill_sandbox_memory_mb: int = 256
    skill_sandbox_cpus: float = 1.0
    skill_sandbox_pids: int = 64
    skill_sandbox_tmpfs_mb: int = 64
    skill_sandbox_network_enabled: bool = False
    skill_script_timeout_seconds: float = 30.0
    skill_script_max_output_bytes: int = 30_000
    skill_resource_max_bytes: int = 1_000_000

    @classmethod
    def from_env(cls) -> "Settings":
        load_env_file()
        api_style = os.getenv("LLM_API_STYLE", "anthropic").lower()
        if api_style not in {"anthropic", "openai"}:
            raise ValueError("LLM_API_STYLE must be 'anthropic' or 'openai'")
        auth_mode = os.getenv("LLM_AUTH_MODE", "auto").lower()
        if auth_mode not in {"auto", "bearer", "x-api-key"}:
            raise ValueError("LLM_AUTH_MODE must be 'auto', 'bearer', or 'x-api-key'")
        ocr_mode = os.getenv("OCR_MODE", "force").lower()
        if ocr_mode not in {"auto", "force"}:
            raise ValueError("OCR_MODE must be 'auto' or 'force'")
        skill_sandbox_backend = os.getenv("SKILL_SANDBOX_BACKEND", "docker").lower()
        if skill_sandbox_backend not in {"docker", "unsafe-local"}:
            raise ValueError("SKILL_SANDBOX_BACKEND must be 'docker' or 'unsafe-local'")
        return cls(
            llm_base_url=os.getenv(
                "LLM_BASE_URL", "https://ark.cn-beijing.volces.com/api/coding"
            ).rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", "deepseek-v4-flash-ga-260731"),
            llm_api_style=api_style,
            llm_auth_mode=auth_mode,
            llm_timeout_seconds=_float_env("LLM_TIMEOUT_SECONDS", 180.0),
            max_agent_turns=_int_env("MAX_AGENT_LOOP_COUNT", _int_env("MAX_AGENT_TURNS", 8)),
            history_turns=_int_env("HISTORY_TURNS", 6),
            history_compression_enabled=_bool_env("HISTORY_COMPRESSION_ENABLED", False),
            history_compression_threshold=_float_env("HISTORY_COMPRESSION_THRESHOLD", 0.8),
            context_window_tokens=_int_env("CONTEXT_WINDOW_TOKENS", 32768),
            max_tool_calls=_int_env("MAX_TOOL_CALLS", 16),
            max_retrieval_rounds=_int_env("MAX_RETRIEVAL_ROUNDS", 2),
            max_parallel_tools=_int_env("MAX_PARALLEL_TOOLS", 4),
            tool_timeout_seconds=_float_env("TOOL_TIMEOUT_SECONDS", 45.0),
            database_path=Path(
                os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "harness.db"))
            ),
            skills_path=Path(
                os.getenv(
                    "SKILLS_PATH",
                    str(
                        PROJECT_ROOT / "skills"
                        if (PROJECT_ROOT / "skills").exists()
                        else BUILTIN_SKILLS_PATH
                    ),
                )
            ),
            ncbi_email=os.getenv("NCBI_EMAIL", "research-agent-harness@example.com"),
            ncbi_api_key=os.getenv("NCBI_API_KEY") or None,
            arxiv_contact_email=os.getenv(
                "ARXIV_CONTACT_EMAIL", "research-agent-harness@example.com"
            ),
            knowledge_storage_path=Path(
                os.getenv("KNOWLEDGE_STORAGE_PATH", str(PROJECT_ROOT / "data" / "knowledge"))
            ),
            knowledge_max_file_size=_int_env("KNOWLEDGE_MAX_FILE_SIZE", 25 * 1024 * 1024),
            embedding_model=os.getenv("EMBEDDING_MODEL", "local-hash-256"),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL") or None,
            embedding_api_key=os.getenv("EMBEDDING_API_KEY") or None,
            ocr_languages=os.getenv("OCR_LANGUAGES", "chi_sim+jpn+eng"),
            ocr_mode=ocr_mode,
            skill_sandbox_backend=skill_sandbox_backend,
            skill_sandbox_image=os.getenv(
                "SKILL_SANDBOX_IMAGE", "agentic-rag-skill-sandbox:latest"
            ),
            skill_sandbox_memory_mb=_int_env("SKILL_SANDBOX_MEMORY_MB", 256),
            skill_sandbox_cpus=_float_env("SKILL_SANDBOX_CPUS", 1.0),
            skill_sandbox_pids=_int_env("SKILL_SANDBOX_PIDS", 64),
            skill_sandbox_tmpfs_mb=_int_env("SKILL_SANDBOX_TMPFS_MB", 64),
            skill_sandbox_network_enabled=_bool_env("SKILL_SANDBOX_NETWORK_ENABLED", False),
            skill_script_timeout_seconds=_float_env("SKILL_SCRIPT_TIMEOUT_SECONDS", 30.0),
            skill_script_max_output_bytes=_int_env("SKILL_SCRIPT_MAX_OUTPUT_BYTES", 30_000),
            skill_resource_max_bytes=_int_env("SKILL_RESOURCE_MAX_BYTES", 1_000_000),
        )
