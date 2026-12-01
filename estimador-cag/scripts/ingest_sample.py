#!/usr/bin/env python
"""Ingerir los presupuestos de ``data/budgets_sample.json`` en ``POST /embeddings/ingest``.

Antes de enviar nada espera a que la API responda en ``/openapi.json``, porque suele
arrancar en otra ventana. Un presupuesto que ya estaba ingerido (409) no es un error:
así el script se puede ejecutar varias veces sin duplicar datos.

Uso, con la API levantada::

    API_BASE_URL=http://127.0.0.1:8080 uv run python scripts/ingest_sample.py

Solo usa ``httpx`` y la biblioteca estándar: no importa el paquete ``app``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

#: Raíz del proyecto, para localizar el dataset sin depender del directorio de trabajo.
ROOT = Path(__file__).resolve().parents[1]

#: Dataset sintético de presupuestos históricos.
SAMPLE_PATH = ROOT / "data" / "budgets_sample.json"

#: URL base por defecto; coincide con el puerto que usa ``arrancar.cmd``.
DEFAULT_BASE_URL = "http://127.0.0.1:8080"

#: Número de intentos para esperar a que la API arranque.
WAIT_ATTEMPTS = 30

#: Segundos entre intentos de espera.
WAIT_INTERVAL_SECONDS = 2.0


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


def build_ingest_body(budget: dict[str, Any]) -> dict[str, Any]:
    """Construir el cuerpo de ``POST /embeddings/ingest`` para un presupuesto.

    La ruta de origen sigue la convención ``data/budgets/{budget_id}.json``, que también usan los tests.

    :param budget: Presupuesto tal como aparece en el dataset.
    :returns: Diccionario con ``source_path``, ``document_type`` y ``content``.
    """
    return {
        "source_path": f"data/budgets/{budget['budget_id']}.json",
        "document_type": "historical_budget",
        "content": budget,
    }


def wait_for_api(
    client: httpx.Client,
    attempts: int = WAIT_ATTEMPTS,
    interval: float = WAIT_INTERVAL_SECONDS,
    sleep: Callable[[float], None] | None = None,
) -> None:
    """Esperar a que la API responda ``200`` en ``/openapi.json``.

    :param client: Cliente HTTP con la URL base de la API.
    :param attempts: Número máximo de intentos.
    :param interval: Segundos entre intentos.
    :param sleep: Función de espera; si es ``None`` se usa ``time.sleep`` en el momento de la llamada.
    :raises RuntimeError: Si la API no responde dentro de los intentos previstos.
    """
    wait = sleep if sleep is not None else time.sleep
    for _ in range(attempts):
        try:
            if client.get("/openapi.json").status_code == 200:
                return
        except httpx.TransportError:
            pass
        wait(interval)
    raise RuntimeError(f"La API no ha respondido tras {attempts} intentos. Revisa la ventana de la API.")


def ingest_all(client: httpx.Client, budgets: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Enviar cada presupuesto y contar los resultados.

    Un 200 cuenta como ``created``, un 409 como ``already_ingested`` y cualquier otro código como ``failed``.

    :param client: Cliente HTTP con la URL base de la API.
    :param budgets: Presupuestos a ingerir, en orden.
    :returns: Recuento por resultado.
    """
    counts = {"created": 0, "already_ingested": 0, "failed": 0}
    for budget in budgets:
        body = build_ingest_body(budget)
        response = client.post("/embeddings/ingest", json=body)
        if response.status_code == 200:
            counts["created"] += 1
            print(f"OK        {body['source_path']} ({response.json()['chunks_created']} chunks)")
        elif response.status_code == 409:
            counts["already_ingested"] += 1
            print(f"YA EXISTE {body['source_path']} (document_id={response.json()['document_id']})")
        else:
            counts["failed"] += 1
            print(f"ERROR     {body['source_path']} (HTTP {response.status_code}): {response_detail(response)}")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    """Leer el dataset, esperar a la API e ingerir todos los presupuestos.

    :param argv: Reservado; el script no admite opciones.
    :returns: 0 si ningún presupuesto falló; 1 en caso contrario.
    """
    del argv
    base_url = os.environ.get("API_BASE_URL", DEFAULT_BASE_URL)
    budgets = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    try:
        with httpx.Client(base_url=base_url, timeout=120.0) as client:
            wait_for_api(client)
            counts = ingest_all(client, budgets)
    except (RuntimeError, httpx.HTTPError) as exc:
        print(f"Error de ingesta: {exc}", file=sys.stderr)
        return 1
    print(f"Resumen: {counts['created']} creados, {counts['already_ingested']} ya existían, {counts['failed']} fallidos.")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
