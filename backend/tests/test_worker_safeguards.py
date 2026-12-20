"""Tests for the single-worker deployment safeguards."""

from __future__ import annotations

import json
import logging
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import concurrency
from app.core.concurrency import configured_worker_count, warn_if_multiple_workers
from app.core.config import Settings
from app.main import create_app

_BACKEND_DIR = Path(__file__).resolve().parents[1]


def _startup_client() -> TestClient:
    # Dev bypass skips the auth-secret startup check, as in test_analyze.py.
    return TestClient(create_app(Settings(api_dev_bypass_auth=True, vlm_enabled=False)))


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def concurrency_records() -> Iterator[list[logging.LogRecord]]:
    """Capture records of the concurrency logger directly.

    create_app() reconfigures the root logger, so pytest's caplog handler on
    the root logger is not reliable here.
    """
    handler = _ListHandler()
    concurrency.logger.addHandler(handler)
    previous_level = concurrency.logger.level
    concurrency.logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        concurrency.logger.removeHandler(handler)
        concurrency.logger.setLevel(previous_level)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, None),
        ({"WEB_CONCURRENCY": ""}, None),
        ({"WEB_CONCURRENCY": "   "}, None),
        ({"WEB_CONCURRENCY": "four"}, None),
        ({"WEB_CONCURRENCY": "1"}, 1),
        ({"WEB_CONCURRENCY": " 3 "}, 3),
        ({"WEB_CONCURRENCY": "0"}, 0),
    ],
)
def test_configured_worker_count_parses_web_concurrency(
    environ: dict[str, str], expected: int | None
) -> None:
    assert configured_worker_count(environ) == expected


def test_configured_worker_count_reads_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    assert configured_worker_count() == 2

    monkeypatch.delenv("WEB_CONCURRENCY")
    assert configured_worker_count() is None


@pytest.mark.parametrize("value", ["2", "8"])
def test_warns_when_multiple_workers_are_requested(
    value: str, concurrency_records: list[logging.LogRecord]
) -> None:
    assert warn_if_multiple_workers({"WEB_CONCURRENCY": value}) is True

    warnings = [r for r in concurrency_records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert f"WEB_CONCURRENCY={value}" in message
    assert "--workers 1" in message
    assert "MAX_CONCURRENT_ANALYSES" in message


@pytest.mark.parametrize("environ", [{}, {"WEB_CONCURRENCY": "1"}, {"WEB_CONCURRENCY": "x"}])
def test_does_not_warn_for_a_single_worker(
    environ: dict[str, str], concurrency_records: list[logging.LogRecord]
) -> None:
    assert warn_if_multiple_workers(environ) is False
    assert concurrency_records == []


def test_app_startup_warns_when_web_concurrency_requests_multiple_workers(
    monkeypatch: pytest.MonkeyPatch, concurrency_records: list[logging.LogRecord]
) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "4")

    with _startup_client() as client:
        assert client.get("/health").status_code == 200

    assert any(
        r.levelno == logging.WARNING and "WEB_CONCURRENCY=4" in r.getMessage()
        for r in concurrency_records
    )


def test_app_startup_is_quiet_for_a_single_worker(
    monkeypatch: pytest.MonkeyPatch, concurrency_records: list[logging.LogRecord]
) -> None:
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)

    with _startup_client() as client:
        assert client.get("/health").status_code == 200

    assert not [r for r in concurrency_records if r.levelno >= logging.WARNING]


def _dockerfile_cmd() -> list[str]:
    dockerfile_path = _BACKEND_DIR / "Dockerfile"
    if not dockerfile_path.is_file():
        pytest.skip("Dockerfile is not available (for example inside the Docker image).")
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    match = re.search(r"^CMD\s+(\[.*\])\s*$", dockerfile, flags=re.MULTILINE)
    assert match, "Dockerfile must define an exec-form CMD"
    return json.loads(match.group(1))


def test_dockerfile_pins_a_single_uvicorn_worker() -> None:
    """An explicit --workers 1 overrides any WEB_CONCURRENCY passed at runtime."""
    cmd = _dockerfile_cmd()

    assert cmd[0] == "uvicorn"
    assert "--workers" in cmd, shlex.join(cmd)
    assert cmd[cmd.index("--workers") + 1] == "1"
