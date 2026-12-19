"""Single source of truth for database connection settings.

Every script and the API build their connection URL here, from the same variables as
docker-compose.yml (environment first, then solution/.env, then defaults):

  DB_HOST (localhost)  DB_PORT (5434)  DB_NAME (mednumtrust)
  POSTGRES_PASSWORD    MNT_API_PASSWORD    MNT_INGEST_PASSWORD

A full URL can still be forced per role: ADMIN_DATABASE_URL, API_DATABASE_URL, INGEST_DATABASE_URL.
Inside docker compose the services set DB_HOST=db and DB_PORT=5432.
"""
from __future__ import annotations

import os
from pathlib import Path

SOL = Path(__file__).resolve().parent
_ROLES = {
    "admin": ("postgres", "POSTGRES_PASSWORD", "postgres", "ADMIN_DATABASE_URL"),
    "api": ("mnt_api", "MNT_API_PASSWORD", "change_me_api", "API_DATABASE_URL"),
    "ingest": ("mnt_ingest", "MNT_INGEST_PASSWORD", "change_me_ingest", "INGEST_DATABASE_URL"),
}


def _dotenv() -> dict[str, str]:
    p = SOL / ".env"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.split(" #", 1)[0].strip()                 # inline comment
                out[k.strip()] = v.strip('"').strip("'")
    return out


def env(name: str, default: str | None = None) -> str | None:
    if name in os.environ:
        return os.environ[name]
    return _dotenv().get(name, default)


def db_url(role: str = "api") -> str:
    """Connection URL for role 'admin' | 'api' | 'ingest'."""
    user, pwd_var, pwd_default, override = _ROLES[role]
    if env(override):
        return env(override)
    host, port, name = env("DB_HOST", "localhost"), env("DB_PORT", "5434"), env("DB_NAME", "mednumtrust")
    return f"postgresql://{user}:{env(pwd_var, pwd_default)}@{host}:{port}/{name}"
