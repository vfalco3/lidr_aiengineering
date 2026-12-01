#!/usr/bin/env python
"""Arranque completo de la Sesión 08, igual en Windows, Linux y macOS.

Lo lanzan los envoltorios ``arrancar.cmd`` (Windows) y ``arrancar.sh`` (Linux/macOS),
o directamente::

    uv run python arrancar.py

Pasos, en orden:

1. Crea ``.env`` desde ``.env.example`` si no existe y para para que lo rellenes.
2. Comprueba que ``OPENAI_API_KEY`` tiene valor: la de Anthropic no sirve para embeddings.
3. ``uv sync`` y levanta PostgreSQL con pgvector (``docker compose up -d --wait postgres``).
4. Aplica las migraciones con ``alembic upgrade head``.
5. Ejecuta los tests de la sesión, con la base ``estimator_test`` para los de integración.
6. Arranca la API en el puerto 8080: en otra consola en Windows, en segundo plano en Linux (log en ``api.log``).
7. Ingiere ``data/budgets_sample.json`` y guarda la salida de las consultas en ``output_examples.txt``.

Un paso que falla detiene el arranque y explica el motivo. Una prueba en rojo no lo detiene.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

#: Raíz del proyecto: el directorio que contiene este archivo.
ROOT = Path(__file__).resolve().parent

#: Base de datos dedicada a los tests de integración; nunca la de trabajo.
TEST_DATABASE_URL = "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator_test"

#: Puerto de la API que usan dev.py, los scripts de ingesta y consultas.
API_PORT = 8080

#: URL base de la API en esta máquina.
API_BASE_URL = f"http://127.0.0.1:{API_PORT}"

#: Log de la API cuando corre en segundo plano (Linux y macOS).
API_LOG = ROOT / "api.log"

#: Salida final de las consultas de ejemplo.
OUTPUT_EXAMPLES = ROOT / "output_examples.txt"

#: Tests de la sesión; los de integración usan TEST_DATABASE_URL.
TEST_PATHS: tuple[str, ...] = (
    "tests/test_embedding_schemas.py",
    "tests/test_embedding_chunker.py",
    "tests/test_embedding_embedder.py",
    "tests/test_embedding_router.py",
    "tests/test_embedding_models.py",
    "tests/test_embedding_integration.py",
    "tests/test_query_examples.py",
    "tests/test_ingest_sample.py",
)

#: Coincide con una línea ``OPENAI_API_KEY=`` seguida de un valor real (una letra o dígito, con comillas opcionales).
OPENAI_KEY_PATTERN = re.compile(r"^OPENAI_API_KEY=[\"']?[A-Za-z0-9]", re.MULTILINE)

#: Valor de ``CREATE_NEW_CONSOLE`` en Windows; se escribe fijo para no depender de la plataforma.
WINDOWS_NEW_CONSOLE = 0x00000010

#: Mensaje que se muestra cuando falta la clave de OpenAI.
OPENAI_MISSING_MESSAGE = (
    "ERROR: falta OPENAI_API_KEY en .env.\n"
    "El pipeline de embeddings usa OpenAI. La clave de Anthropic no sirve para esto.\n"
    "Añade una línea OPENAI_API_KEY=sk-... al archivo .env y vuelve a ejecutar el arranque."
)


def has_openai_key(env_text: str) -> bool:
    """Indica si el contenido de ``.env`` define ``OPENAI_API_KEY`` con un valor.

    :param env_text: Contenido bruto del archivo ``.env``.
    :returns: ``True`` si la línea existe y tiene un valor que empieza por letra o dígito.
    """
    return OPENAI_KEY_PATTERN.search(env_text) is not None


def pytest_command() -> list[str]:
    """Orden de ``uv run pytest`` con los tests de la sesión.

    :returns: Lista de argumentos para ``subprocess``.
    """
    return ["uv", "run", "pytest", *TEST_PATHS, "-v"]


def api_popen_kwargs(os_name: str, log_file: IO[str] | None) -> dict[str, Any]:
    """Parámetros de ``subprocess.Popen`` para dejar la API corriendo sin bloquear el arranque.

    En Windows se abre en una consola nueva. En Linux y macOS corre en una sesión propia y su
    salida va a ``api.log``, para que siga viva aunque cierres esta terminal.

    :param os_name: Valor de ``os.name`` (``"nt"`` en Windows).
    :param log_file: Archivo donde escribir la salida; solo se usa fuera de Windows.
    :returns: Argumentos adicionales para ``Popen``.
    """
    if os_name == "nt":
        return {"creationflags": WINDOWS_NEW_CONSOLE}
    return {"start_new_session": True, "stdout": log_file, "stderr": subprocess.STDOUT}


def run(cmd: Sequence[str], *, capture: bool = False, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Ejecutar un comando desde la raíz del proyecto.

    :param cmd: Argumentos del comando.
    :param capture: ``True`` para recoger la salida en vez de mostrarla.
    :param env: Variables de entorno del proceso; ``None`` hereda las actuales.
    :returns: El resultado del proceso.
    """
    print("> " + " ".join(cmd))
    return subprocess.run(list(cmd), cwd=ROOT, capture_output=capture, text=True, env=env, check=False)


def step(cmd: Sequence[str], error_message: str, env: dict[str, str] | None = None) -> bool:
    """Ejecutar un paso obligatorio y explicar el fallo si no termina bien.

    :param cmd: Argumentos del comando.
    :param error_message: Texto que se muestra si el paso falla.
    :param env: Variables de entorno del proceso.
    :returns: ``True`` si el comando terminó con código 0.
    """
    if run(cmd, env=env).returncode != 0:
        print(f"ERROR: {error_message}")
        return False
    return True


def start_api() -> None:
    """Arrancar ``scripts/dev.py`` en el puerto de la API, sin bloquear.

    :raises OSError: Si no se puede lanzar ``uv``.
    """
    log_file = None if os.name == "nt" else API_LOG.open("w", encoding="utf-8")
    kwargs = api_popen_kwargs(os.name, log_file)
    subprocess.Popen(["uv", "run", "python", "scripts/dev.py", "--port", str(API_PORT)], cwd=ROOT, **kwargs)
    if log_file is None:
        print(f"API abierta en otra consola, en {API_BASE_URL}.")
    else:
        print(f"API en segundo plano en {API_BASE_URL}. Log: {API_LOG.name}")


def main() -> int:
    """Ejecutar todos los pasos del arranque en orden.

    :returns: 0 si todo ha ido bien; 1 en el primer paso obligatorio que falla.
    """
    os.chdir(ROOT)
    env_file = ROOT / ".env"

    if not env_file.exists():
        shutil.copyfile(ROOT / ".env.example", env_file)
        print("Se ha creado .env. Rellena OPENAI_API_KEY y ANTHROPIC_API_KEY, y vuelve a ejecutar el arranque.")
        return 1

    if not has_openai_key(env_file.read_text(encoding="utf-8")):
        print(OPENAI_MISSING_MESSAGE)
        return 1

    if not step(["uv", "sync"], "uv sync ha fallado."):
        return 1

    if not step(
        ["docker", "compose", "up", "-d", "--wait", "postgres"],
        "No se ha podido levantar PostgreSQL. Comprueba que Docker está abierto.",
    ):
        return 1

    step(
        ["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "estimator", "-d", "estimator", "-c", "SELECT version();"],
        "No se puede consultar PostgreSQL.",
    )
    # La base de tests puede existir ya; el error de CREATE DATABASE se ignora a propósito.
    run(
        ["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "estimator", "-d", "estimator", "-c", "CREATE DATABASE estimator_test;"],
        capture=True,
    )

    if not step(["uv", "run", "alembic", "upgrade", "head"], "La migración ha fallado."):
        return 1

    test_env = {**os.environ, "TEST_DATABASE_URL": TEST_DATABASE_URL, "PYTHONUTF8": "1"}
    if run(pytest_command(), env=test_env).returncode != 0:
        print("Hay tests en rojo. Revisa la salida; el arranque continúa.")

    start_api()

    api_env = {**os.environ, "API_BASE_URL": API_BASE_URL, "PYTHONUTF8": "1"}
    if not step(["uv", "run", "python", "scripts/ingest_sample.py"], "La ingesta ha fallado. Revisa la API.", env=api_env):
        return 1

    query = run(["uv", "run", "python", "scripts/query_examples.py"], capture=True, env=api_env)
    if query.returncode != 0:
        print(query.stderr.strip())
        print("ERROR: las consultas han fallado. Revisa la API y la clave de OpenAI.")
        return 1
    OUTPUT_EXAMPLES.write_text(query.stdout, encoding="utf-8")
    print(f"{OUTPUT_EXAMPLES.name} generado con la salida real.")

    print(f"API en {API_BASE_URL} (docs en /docs)")
    print("Interfaz Streamlit en http://localhost:8501")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
