import logging
import os
from typing import List, Optional, Sequence
from urllib.parse import urlparse

logger = logging.getLogger("voiceminer.config")

DEFAULT_CORS_ALLOWED_ORIGINS: List[str] = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def parse_cors_origins(
    raw_origins: Optional[str],
    default_origins: Sequence[str] = DEFAULT_CORS_ALLOWED_ORIGINS,
) -> List[str]:
    """
    Safely parses comma-separated CORS origins from environment configuration.
    - When unset or empty, falls back to explicit local development frontend origins.
    - Never permits wildcard '*' or malformed/non-HTTP(S) origins.
    - Fails closed (empty list) if non-empty input contains only invalid/wildcard entries.
    """
    if raw_origins is None or not raw_origins.strip():
        return list(default_origins)

    validated: List[str] = []
    seen = set()
    for token in raw_origins.split(","):
        candidate = token.strip()
        if not candidate:
            continue
        if "*" in candidate:
            logger.warning("Rejected wildcard CORS origin entry.")
            continue
        parsed = urlparse(candidate)
        if parsed.scheme not in {"http", "https"}:
            logger.warning("Rejected CORS origin with unsupported scheme.")
            continue
        if not parsed.netloc or parsed.username or parsed.password:
            logger.warning("Rejected malformed or credential-bearing CORS origin.")
            continue
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.params:
            logger.warning("Rejected CORS origin with unexpected path or query.")
            continue

        normalized = f"{parsed.scheme}://{parsed.netloc}"
        if normalized not in seen:
            seen.add(normalized)
            validated.append(normalized)

    return validated


def parse_cors_allow_credentials(
    raw_value: Optional[str],
    allowed_origins: Sequence[str],
) -> bool:
    """
    Credentials are disabled by default (not used by VoiceMiner API) and are strictly
    disallowed alongside any wildcard origin.
    """
    enabled = (raw_value or "false").strip().lower() == "true"
    if enabled and ("*" in allowed_origins or not allowed_origins):
        return False
    return enabled


class Settings:
    PROJECT_NAME: str = "VoiceMiner"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./backend/voiceminer.db")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    SENTIMENT_MODEL: str = os.getenv("SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest")
    DEFAULT_CLUSTERS: int = 6
    SIMILARITY_THRESHOLD: float = 0.35
    CORS_ORIGINS: List[str] = parse_cors_origins(os.getenv("CORS_ALLOWED_ORIGINS"))
    CORS_ALLOW_CREDENTIALS: bool = parse_cors_allow_credentials(
        os.getenv("CORS_ALLOW_CREDENTIALS"), CORS_ORIGINS
    )
    CORS_ALLOWED_METHODS: List[str] = ["GET", "POST", "OPTIONS"]
    CORS_ALLOWED_HEADERS: List[str] = ["Content-Type", "Accept", "Authorization"]


settings = Settings()
