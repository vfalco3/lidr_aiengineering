"""Motor y sesiones asíncronas de SQLAlchemy para el pipeline de embeddings.

El motor usa el driver ``asyncpg`` y la URL de :data:`app.config.settings.DATABASE_URL`.
Crear el motor no abre conexiones: estas se abren en la primera consulta.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings


@lru_cache
def get_engine() -> AsyncEngine:
    """Crear una sola vez el motor asíncrono del proceso.

    ``pool_pre_ping`` comprueba la conexión antes de usarla, para sobrevivir a reinicios de Postgres.

    :returns: El :class:`~sqlalchemy.ext.asyncio.AsyncEngine` apuntando a ``DATABASE_URL``.
    """
    return create_async_engine(settings.DATABASE_URL, pool_pre_ping=True)


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Fábrica de sesiones asíncronas sobre el motor del proceso.

    ``expire_on_commit=False`` evita recargas implícitas de atributos después del commit.

    :returns: Un ``async_sessionmaker`` listo para abrir sesiones.
    """
    return async_sessionmaker(get_engine(), expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Proveer una sesión por petición como dependencia de FastAPI.

    Si la petición falla antes de ``commit``, al cerrar la sesión se hace ``rollback``
    y no queda ninguna fila a medias. Es el punto de sustitución de los tests mediante
    ``app.dependency_overrides``.

    :yields: Una :class:`~sqlalchemy.ext.asyncio.AsyncSession` que se cierra al terminar la petición.
    """
    async with get_session_factory()() as session:
        yield session
