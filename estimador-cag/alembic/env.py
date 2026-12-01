"""Entorno de ejecución de Alembic con SQLAlchemy asíncrono (plantilla ``async``).

- La URL sale de la variable de entorno ``DATABASE_URL``; si no está, de la configuración
  de la aplicación (que también lee ``DATABASE_URL`` o su valor por defecto).
- ``do_run_migrations`` registra el tipo ``vector`` de pgvector en el dialecto. Sin esto,
  ``alembic check`` no reconoce las columnas ``vector`` y genera migraciones inconsistentes.
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

import pgvector.sqlalchemy
from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import settings
from app.embedding_pipeline.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def get_database_url() -> str:
    """Resolver la URL de conexión: primero ``DATABASE_URL`` del entorno, luego la configuración.

    :returns: URL SQLAlchemy con driver ``asyncpg``.
    """
    return os.environ.get("DATABASE_URL") or settings.DATABASE_URL


def run_migrations_offline() -> None:
    """Generar el SQL de las migraciones sin conectarse a la base de datos.

    Se usa con ``alembic upgrade head --sql``.
    """
    context.configure(
        url=get_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Registrar el tipo ``vector`` de pgvector y ejecutar las migraciones sobre una conexión.

    :param connection: Conexión síncrona que ``run_sync`` entrega desde la conexión asíncrona.
    """
    connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Abrir un motor asíncrono temporal, ejecutar las migraciones y liberar el motor.

    ``NullPool`` evita dejar conexiones abiertas al terminar el proceso de migración.
    """
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = get_database_url()
    connectable = async_engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Punto de entrada en modo online: ejecuta :func:`run_async_migrations` con ``asyncio.run``."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
