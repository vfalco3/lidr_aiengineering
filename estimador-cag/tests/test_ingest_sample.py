"""Tests de ``scripts/ingest_sample.py`` con un transporte HTTP falso (sin API ni base de datos)."""

from __future__ import annotations

import importlib.util
import json
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "ingest_sample.py"


def load_ingest_sample() -> ModuleType:
    """Cargar ``scripts/ingest_sample.py`` como módulo, fuera del paquete ``app``.

    :returns: El módulo ya ejecutado.
    """
    spec = importlib.util.spec_from_file_location("ingest_sample_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ings = load_ingest_sample()


def sample_budgets(count: int = 3) -> list[dict[str, Any]]:
    """Primeros presupuestos del dataset sintético.

    :param count: Cuántos presupuestos devolver.
    :returns: Lista de presupuestos como diccionarios.
    """
    raw = json.loads((Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json").read_text(encoding="utf-8"))
    return raw[:count]


def test_build_ingest_body_uses_budget_id_in_source_path() -> None:
    """El cuerpo lleva ``source_path`` con el ``budget_id``, el tipo fijo y el presupuesto completo."""
    budget = sample_budgets(1)[0]

    body = ings.build_ingest_body(budget)

    assert body == {
        "source_path": f"data/budgets/{budget['budget_id']}.json",
        "document_type": "historical_budget",
        "content": budget,
    }


def test_ingest_all_counts_created_existing_and_failed() -> None:
    """200 cuenta como creado, 409 como ya existente y 500 como fallido; el orden se respeta."""
    budgets = sample_budgets(3)
    answers = [
        httpx.Response(200, json={"document_id": 1, "chunks_created": 4, "embedding_dimension": 1536, "ingestion_time_ms": 5}),
        httpx.Response(409, json={"detail": "Document already ingested", "document_id": 2}),
        httpx.Response(500, json={"detail": "x"}),
    ]
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["source_path"])
        return answers.pop(0)

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        counts = ings.ingest_all(client, budgets)

    assert counts == {"created": 1, "already_ingested": 1, "failed": 1}
    assert sent == [ings.build_ingest_body(budget)["source_path"] for budget in budgets]


def test_wait_for_api_returns_once_the_api_answers() -> None:
    """Si la API tarda en arrancar, el script reintenta hasta que ``/openapi.json`` responde 200."""
    answers = [httpx.ConnectError("sin conexión"), httpx.Response(503), httpx.Response(200, json={})]
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        ings.wait_for_api(client, attempts=5, interval=0.5, sleep=sleeps.append)

    assert answers == []
    assert sleeps == [0.5, 0.5]


def test_wait_for_api_raises_after_the_last_attempt() -> None:
    """Si la API no responde en todos los intentos, la espera falla con un mensaje claro."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin conexión")

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="La API no ha respondido"):
            ings.wait_for_api(client, attempts=2, interval=0, sleep=lambda seconds: None)


def test_main_returns_zero_when_every_budget_is_stored(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Con la API lista y todos los presupuestos creados o ya existentes, ``main`` devuelve 0.

    :param monkeypatch: Fixture para sustituir el transporte y fijar la URL.
    :param capsys: Fixture para leer el resumen por consola.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/openapi.json":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"document_id": 1, "chunks_created": 2, "embedding_dimension": 1536, "ingestion_time_ms": 1})

    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    monkeypatch.setattr(ings.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(handler)))

    assert ings.main() == 0
    assert "0 fallidos" in capsys.readouterr().out


def test_main_returns_one_when_the_api_is_unreachable(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Si la API nunca responde, ``main`` devuelve 1 y lo explica por la salida de error.

    :param monkeypatch: Fixture para sustituir el transporte y fijar la URL.
    :param capsys: Fixture para leer la salida de error.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin conexión")

    monkeypatch.setenv("API_BASE_URL", "http://api.test")
    monkeypatch.setattr(ings.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(ings.time, "sleep", lambda seconds: None)

    assert ings.main() == 1
    assert "Error de ingesta" in capsys.readouterr().err


def test_ingest_all_prints_the_api_detail_for_failures(capsys: pytest.CaptureFixture[str]) -> None:
    """Un fallo muestra el motivo que devuelve la API, no solo el código HTTP.

    :param capsys: Fixture para leer la salida por consola.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Falta OPENAI_API_KEY en .env."})

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        counts = ings.ingest_all(client, sample_budgets(1))

    output = capsys.readouterr().out
    assert counts["failed"] == 1
    assert "HTTP 503" in output
    assert "Falta OPENAI_API_KEY en .env." in output
