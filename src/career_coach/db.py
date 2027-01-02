"""Async Postgres connection pool.

Every repo and script must acquire connections from :func:`get_pool`; no module
should create its own pool. A single process-wide pool keeps pgvector codec
registration and connection setup in one place.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import asyncpg
from pgvector.asyncpg import register_vector

from career_coach.config import get_settings

logger = logging.getLogger("career_coach.db")

_pool: asyncpg.Pool | None = None

# Per running copy of the site. A copy that sleeps between requests keeps its
# connections, and all copies together may hold 200 at the pooler, so few each.
_MAX_CONNECTIONS = 2
# Waits between attempts to connect when the database has no free slot.
_CONNECT_RETRY_DELAYS_S = (0.5, 1.0, 2.0, 4.0)

_SUPABASE_POOLER_SUFFIX = ".pooler.supabase.com"
_SESSION_PORT = 5432
_TRANSACTION_PORT = 6543


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Per-connection setup.

    Registers JSON/JSONB codecs so ``dict``/``list`` round-trip without the
    caller having to ``json.dumps`` at every call site. pgvector's codec is
    installed lazily via :func:`pgvector.asyncpg.register_vector` so the import
    cost is only paid once pgvector is actually used by a repo.
    """
    await conn.set_type_codec(
        "jsonb",
        encoder=json.dumps,
        decoder=json.loads,
        schema="pg_catalog",
    )
    await conn.set_type_codec(
        "json",
        encoder=json.dumps,
        decoder=json.loads,
        schema="pg_catalog",
    )
    # Supabase dashboard installs pgvector in the `extensions` schema, not
    # `public`, so detect the schema at runtime rather than hardcoding it.
    vector_schema: str | None = await conn.fetchval(
        "SELECT nspname FROM pg_type "
        "JOIN pg_namespace ON typnamespace = pg_namespace.oid "
        "WHERE typname = 'vector' LIMIT 1"
    )
    if vector_schema is None:
        raise RuntimeError(
            "pgvector type not found. Enable it in Supabase Dashboard → Database → Extensions → vector"
        )
    await register_vector(conn, schema=vector_schema)


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "host.docker.internal")


def is_local_dsn(dsn: str) -> bool:
    """Return True when the DSN's host is this machine, judged by host alone."""
    return urlsplit(dsn).hostname in _LOCAL_HOSTS


def _needs_ssl(dsn: str) -> bool:
    """Return True when the DSN points at a remote host that requires SSL.

    Supabase's Supavisor pooler mandates TLS.  Local docker-compose instances
    and Docker-for-Mac (host.docker.internal) do not.
    """
    return not is_local_dsn(dsn)


def shared_dsn(dsn: str) -> str:
    """Point a Supabase session pooler address at its transaction mode.

    Session mode gives each client a server connection of its own and turns
    new clients away after 15, so a few idle copies of the site block the next
    one. Transaction mode shares them. Any other address is returned as it is.
    """
    parts = urlsplit(dsn)
    host = parts.hostname or ""
    if not host.endswith(_SUPABASE_POOLER_SUFFIX) or parts.port not in (None, _SESSION_PORT):
        return dsn
    netloc = parts.netloc.removesuffix(f":{_SESSION_PORT}")
    return urlunsplit(parts._replace(netloc=f"{netloc}:{_TRANSACTION_PORT}"))


def _is_full(exc: BaseException) -> bool:
    """Return True when the database or its pooler refused one more connection."""
    return isinstance(exc, asyncpg.TooManyConnectionsError) or "EMAXCONN" in str(exc)


async def _connect(*args: Any, **kwargs: Any) -> asyncpg.Connection:
    """Connect, waiting a few seconds for a slot when the database is full."""
    for delay in _CONNECT_RETRY_DELAYS_S:
        try:
            return await asyncpg.connect(*args, **kwargs)
        except asyncpg.PostgresError as exc:
            if not _is_full(exc):
                raise
            logger.warning("Database has no free connection, retrying in %.1fs.", delay)
            await asyncio.sleep(delay)
    return await asyncpg.connect(*args, **kwargs)


async def get_pool() -> asyncpg.Pool:
    """Return the process-wide asyncpg pool, creating it on first call.

    Creating it does not connect: a copy of the site that only serves pages
    takes no connection, and a full database cannot stop it from starting.
    """
    global _pool
    if _pool is None:
        dsn = shared_dsn(get_settings().supabase_db_url)
        remote = _needs_ssl(dsn)
        _pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=0,
            max_size=_MAX_CONNECTIONS,
            max_inactive_connection_lifetime=30.0,
            connect=_connect,
            init=_init_connection,
            ssl="require" if remote else None,
            # Named prepared statements do not survive a transaction pooler. With
            # no cache asyncpg uses the unnamed one, and sends its parse and its run
            # as one unit, which the pooler keeps on a single server connection.
            statement_cache_size=0 if remote else 100,
        )
    return _pool


async def close_pool() -> None:
    """Close the pool. Call from application shutdown hooks and test teardown."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def fetchval(sql: str, *args: Any) -> Any:
    """Convenience: run ``fetchval`` against a pooled connection."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval(sql, *args)


async def fetch(sql: str, *args: Any) -> list[asyncpg.Record]:
    """Convenience: run ``fetch`` against a pooled connection."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows: list[asyncpg.Record] = await conn.fetch(sql, *args)
        return rows


async def execute(sql: str, *args: Any) -> str:
    """Convenience: run ``execute`` against a pooled connection."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        status: str = await conn.execute(sql, *args)
        return status
