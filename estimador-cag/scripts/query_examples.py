#!/usr/bin/env python
"""Lanzar cinco consultas representativas contra ``POST /search`` e imprimir el top-k de cada una.

Las consultas cubren ángulos distintos del corpus de presupuestos:

1. Componente directo conocido: sanity check, debería tener un match casi perfecto.
2. Reformulación semántica: mismo concepto con otro vocabulario.
3. Dominio distinto: algo que no está en el corpus; distancias altas o resultados irrelevantes.
4. Consulta ambigua: corta y genérica; el ranking sin un match dominante.
5. Consulta muy específica: vocabulario técnico preciso.

Ejecución con el servicio levantado (la URL se toma de ``API_BASE_URL``)::

    uv run python scripts/query_examples.py

Con el servicio en Docker, la misma idea con la URL del contenedor::

    API_BASE_URL=http://localhost:8000 uv run python scripts/query_examples.py > output_examples.txt

Este script solo usa ``httpx`` y la biblioteca estándar: no importa el paquete ``app``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence

import httpx

#: URL base del servicio; por defecto la de ``uvicorn --port 8000``.
DEFAULT_BASE_URL = "http://localhost:8000"

#: Número de resultados que se piden y se imprimen por consulta.
DEFAULT_K = 5

#: Longitud máxima del fragmento de ``content`` que se imprime.
SNIPPET_CHARS = 120

#: Cinco consultas con su etiqueta de propósito, en el orden del enunciado.
EXAMPLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("Componente directo conocido", "REST API development with JWT authentication for financial sector"),
    ("Reformulación semántica", "secure backend service with token-based access control for banking applications"),
    ("Dominio distinto", "mobile application for restaurant reservations"),
    ("Consulta ambigua", "integration with external system"),
    ("Consulta muy específica", "migration from monolith to microservices architecture using Kubernetes"),
)


def response_detail(response: httpx.Response) -> str:
    """Extraer el motivo de un error de la API para mostrarlo por pantalla.

    :param response: Respuesta HTTP con error.
    :returns: El campo ``detail`` del JSON si existe; si no, el texto de la respuesta recortado.
    """
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return str(detail) if detail else response.text[:200]


def build_search_payload(query: str, k: int = DEFAULT_K) -> dict[str, object]:
    """Construir el cuerpo JSON de ``POST /search``.

    :param query: Texto de la consulta.
    :param k: Número de resultados solicitados.
    :returns: Diccionario ``{"query": ..., "k": ...}``.
    """
    return {"query": query, "k": k}


def make_snippet(content: str, limit: int = SNIPPET_CHARS) -> str:
    """Compactar los espacios en blanco de un texto y recortarlo a ``limit`` caracteres.

    :param content: Texto original, que puede tener saltos de línea.
    :param limit: Número máximo de caracteres del resultado, sin contar los puntos suspensivos.
    :returns: Una sola línea; termina en ``...`` si se ha recortado.
    """
    flat = " ".join(content.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit].rstrip() + "..."


def format_query_block(label: str, query: str, body: dict[str, object]) -> str:
    """Formatear el top-k de una consulta para leerlo en terminal.

    Por cada resultado se imprime ``chunk_id``, ``distance`` con cuatro decimales,
    ``chunk_type`` y el fragmento del ``content``.

    :param label: Etiqueta del propósito de la consulta.
    :param query: Texto de la consulta.
    :param body: Respuesta JSON de ``POST /search``.
    :returns: Bloque de texto multilínea.
    """
    lines = [f"== {label}", f"   query: {query}", f"   search_time_ms: {body.get('search_time_ms')}"]
    results: Sequence[dict[str, object]] = body.get("results", [])  # type: ignore[assignment]
    if not results:
        lines.append("   (sin resultados)")
    for position, result in enumerate(results, start=1):
        distance = float(result["distance"])  # type: ignore[arg-type]
        lines.append(
            f"   {position}. chunk_id={result['chunk_id']}  distance={distance:.4f}  "
            f"chunk_type={result['chunk_type']}"
        )
        lines.append(f"      {make_snippet(str(result['content']))}")
    return "\n".join(lines)


def run_examples(client: httpx.Client, k: int = DEFAULT_K) -> str:
    """Ejecutar las cinco consultas de ejemplo contra el servicio y formatear las respuestas.

    :param client: Cliente HTTP ya configurado con la URL base.
    :param k: Número de resultados por consulta.
    :returns: Salida completa lista para imprimir o guardar en ``output_examples.txt``.
    :raises httpx.HTTPStatusError: Si alguna consulta responde con error.
    """
    blocks: list[str] = []
    for label, query in EXAMPLE_QUERIES:
        response = client.post("/search", json=build_search_payload(query, k))
        response.raise_for_status()
        blocks.append(format_query_block(label, query, response.json()))
    return "\n\n".join(blocks) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Leer ``API_BASE_URL``, ejecutar las consultas e imprimir el resultado.

    :param argv: Argumentos reservados; el script no admite opciones.
    :returns: 0 si todas las consultas responden; 1 si alguna falla.
    """
    del argv
    base_url = os.environ.get("API_BASE_URL", DEFAULT_BASE_URL)
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        try:
            output = run_examples(client)
        except httpx.HTTPStatusError as exc:
            print(f"Error {exc.response.status_code} en {base_url}/search: {response_detail(exc.response)}", file=sys.stderr)
            return 1
        except httpx.HTTPError as exc:
            print(f"Error al consultar {base_url}/search: {exc}", file=sys.stderr)
            return 1
    print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
