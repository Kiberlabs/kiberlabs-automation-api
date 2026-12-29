"""End-to-end integration tests for KiberLabs Automation API Gateway."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import importlib
import json
import random
import socket
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

import kiberlabs_api.app as app_module
from kiberlabs_api.app import create_app
from kiberlabs_api.config import GatewaySettings
from kiberlabs_api.security import (
    SlidingWindowRateLimiter,
    resolve_public_http_ips,
    validate_public_http_url,
    verify_api_key,
)
from kiberlabs_api.services import (
    LeadWebhookRequest,
    RagDocumentRequest,
    RagQueryRequest,
    SieveBatchRequest,
    _GDPR_OPTOUT_RE,
    _extract_budget_eur,
    _fold_unicode,
    _normalize_lead_text,
    classify_lead_service,
    evaluate_sieve_batch,
    index_rag_document,
)
from kiberlabs_api.storage import GatewayStore


def _build_client(tmp_path: Path, rpm: int = 50) -> TestClient:
    settings = GatewaySettings(
        api_keys=("kl-test-secret-key",),
        db_path=tmp_path / "test_gateway.db",
        rate_limit_requests=rpm,
        rate_limit_window_sec=60,
    )
    return TestClient(create_app(settings))


def test_healthcheck_and_sqlite_wal_mode(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["journal_mode"] == "wal"
        assert "X-Request-ID" in resp.headers


def test_missing_or_invalid_api_key_returns_401(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        assert client.get("/v1/audit/recent").status_code == 401
        assert client.get("/v1/audit/recent", headers={"X-API-Key": "wrong-key"}).status_code == 401


def test_sliding_window_rate_limiter_enforces_429(tmp_path: Path) -> None:
    with _build_client(tmp_path, rpm=2) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        r1 = client.get("/v1/audit/recent", headers=headers)
        r2 = client.get("/v1/audit/recent", headers=headers)
        r3 = client.get("/v1/audit/recent", headers=headers)
        assert r1.status_code == 200 and r1.headers["X-RateLimit-Remaining"] == "1"
        assert r2.status_code == 200 and r2.headers["X-RateLimit-Remaining"] == "0"
        assert r3.status_code == 429 and "Retry-After" in r3.headers


def test_sieve_evaluate_and_ssrf_rejection(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        ok_resp = client.post(
            "/v1/sieve/evaluate",
            headers=headers,
            json={
                "items": [
                    {
                        "sku": "KB-DOCK-01",
                        "title": "Thunderbolt 4 Dock",
                        "supplier_url": "https://supplier.example.com/dock",
                        "supplier_price_eur": 85.0,
                        "target_resale_eur": 159.0,
                        "shipping_cost_eur": 6.0,
                    }
                ]
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["approved_count"] == 1

        ssrf_resp = client.post(
            "/v1/sieve/evaluate",
            headers=headers,
            json={
                "items": [
                    {
                        "sku": "KB-BAD-SSRF",
                        "title": "Internal Metadata SSRF",
                        "supplier_url": "http://169.254.169.254/latest/meta-data",
                        "supplier_price_eur": 10.0,
                        "target_resale_eur": 50.0,
                    }
                ]
            },
        )
        assert ssrf_resp.status_code == 422


def test_lead_webhook_atomic_idempotency_and_spam(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        payload = {
            "channel": "whatsapp",
            "message_id": "wamid-001",
            "sender_id": "client-es-01",
            "text": "Hola, necesitamos bot de WhatsApp con presupuesto de 1.200€",
        }
        first = client.post("/v1/leads/webhook", headers=headers, json=payload)
        dup = client.post("/v1/leads/webhook", headers=headers, json=payload)
        assert first.status_code == 200
        assert first.json()["duplicate"] is False
        assert first.json()["status"] == "HANDOFF_READY"
        assert first.json()["estimated_budget_eur"] == 1200.0
        assert dup.status_code == 200
        assert dup.json()["duplicate"] is True
        assert dup.json()["status"] == "DUPLICATE_IGNORED"

        spam = client.post(
            "/v1/leads/webhook",
            headers=headers,
            json={
                "channel": "telegram",
                "message_id": "tg-999",
                "sender_id": "spammer",
                "text": "Free crypto airdrop click now!",
            },
        )
        assert spam.status_code == 200
        assert spam.json()["status"] == "SPAM_BLOCKED"


def test_rag_index_grounded_query_and_abstention(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        ing = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "REG-01",
                "title": "B2B Compliance Policy",
                "content": (
                    "Article 4: Breach Notification\n"
                    "Processors must notify controllers within 72 hours of a confirmed data breach."
                ),
            },
        )
        assert ing.status_code == 200
        assert ing.json()["chunks_indexed"] == 1

        hit = client.post(
            "/v1/rag/query",
            headers=headers,
            json={"query": "data breach notification 72 hours"},
        )
        assert hit.status_code == 200
        assert hit.json()["status"] == "GROUNDED"
        assert hit.json()["citations"][0]["doc_id"] == "REG-01"

        abstain = client.post(
            "/v1/rag/query",
            headers=headers,
            json={"query": "quantum aerospace thruster propellant formula"},
        )
        assert abstain.status_code == 200
        assert abstain.json()["status"] == "INSUFFICIENT_EVIDENCE"
        assert abstain.json()["citations"] == []


def test_multithreaded_concurrency_no_leaks_or_500s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened_conns: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened_conns.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)

    settings = GatewaySettings(
        api_keys=("kl-test-secret-key",),
        db_path=tmp_path / "mt_gateway.db",
        rate_limit_requests=200,
        rate_limit_window_sec=60,
    )
    with TestClient(create_app(settings)) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        seed_rag = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "MT-REG",
                "title": "Concurrency Policy",
                "content": "Article 1: SLA\nAutomated gateway webhooks handle idempotent delivery within 72 hours.",
            },
        )
        assert seed_rag.status_code == 200

        def task(idx: int) -> tuple[str, int, dict[str, object]]:
            kind = idx % 5
            if kind == 0:
                r = client.get("/health")
                return ("health", r.status_code, {"rid": r.headers.get("X-Request-ID")})
            if kind == 1:
                r = client.post(
                    "/v1/sieve/evaluate",
                    headers=headers,
                    json={
                        "items": [
                            {
                                "sku": f"MT-SKU-{idx}",
                                "title": "EU Dock",
                                "supplier_url": "https://supplier.example.com/item",
                                "supplier_price_eur": 40.0,
                                "target_resale_eur": 95.0,
                                "shipping_cost_eur": 5.0,
                            }
                        ]
                    },
                )
                return ("sieve", r.status_code, {"rid": r.headers.get("X-Request-ID")})
            if kind == 2:
                r = client.post(
                    "/v1/leads/webhook",
                    headers=headers,
                    json={
                        "channel": "whatsapp",
                        "message_id": "shared-mt-wamid",
                        "sender_id": "lead-mt",
                        "text": "Presupuesto 1.500 EUR",
                    },
                )
                return ("webhook", r.status_code, {"rid": r.headers.get("X-Request-ID"), "body": r.json()})
            if kind == 3:
                r = client.post(
                    "/v1/rag/query",
                    headers=headers,
                    json={"query": "idempotent delivery 72 hours"},
                )
                return ("rag", r.status_code, {"rid": r.headers.get("X-Request-ID")})
            r = client.get("/v1/audit/recent?limit=10", headers=headers)
            return ("audit", r.status_code, {"rid": r.headers.get("X-Request-ID")})

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(task, range(50)))

        assert all(code == 200 for _, code, _ in outcomes)
        assert all(bool(meta["rid"]) for _, _, meta in outcomes)
        webhook_bodies = [meta["body"] for kind, _, meta in outcomes if kind == "webhook"]
        assert len(webhook_bodies) == 10
        assert sum(1 for b in webhook_bodies if b["duplicate"] is False) == 1  # type: ignore[index]

    assert len(opened_conns) > 0
    for conn in opened_conns:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_audit_middleware_logs_500_on_unhandled_exception(tmp_path: Path) -> None:
    settings = GatewaySettings(
        api_keys=("kl-test-secret-key",),
        db_path=tmp_path / "err_gateway.db",
    )
    app = create_app(settings)

    @app.get("/boom-test")
    def boom_route() -> None:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/boom-test")
        assert resp.status_code == 500

        audit_resp = client.get("/v1/audit/recent?limit=10", headers={"X-API-Key": "kl-test-secret-key"})
        assert audit_resp.status_code == 200
        items = audit_resp.json()["items"]
        assert any(item["path"] == "/boom-test" and item["status_code"] == 500 for item in items)


def test_lazy_app_import_and_api_key_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    importlib.reload(app_module)
    assert not (tmp_path / "data" / "gateway.db").exists()

    monkeypatch.delenv("KIBERLABS_API_KEYS", raising=False)
    monkeypatch.delenv("KIBERLABS_ENV", raising=False)
    with pytest.raises(ValueError, match="KIBERLABS_API_KEYS"):
        GatewaySettings.from_env()

    monkeypatch.setenv("KIBERLABS_API_KEYS", "   ,  ")
    with pytest.raises(ValueError, match="KIBERLABS_API_KEYS"):
        GatewaySettings.from_env()

    monkeypatch.setenv("KIBERLABS_API_KEYS", "kl-dev-demo-key")
    dev_cfg = GatewaySettings.from_env()
    assert dev_cfg.api_keys == ("kl-dev-demo-key",)

    monkeypatch.setenv("KIBERLABS_ENV", "production")
    with pytest.raises(ValueError, match="production"):
        GatewaySettings.from_env()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://127.1/",
        "http://100.64.0.1/",
        "http://user:pass@example.com/",
        "http://[::ffff:127.0.0.1]/",
        "http://[2002:7f00:1::]/",
        "http://[2001:0000:7f00:0001::]/",
        "http://example.com\t/",
    ],
)
def test_sieve_rejects_non_finite_floats_and_obfuscated_ssrf(tmp_path: Path, bad_url: str) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        ssrf_resp = client.post(
            "/v1/sieve/evaluate",
            headers=headers,
            json={
                "items": [
                    {
                        "sku": "SSRF-1",
                        "title": "Obfuscated SSRF",
                        "supplier_url": bad_url,
                        "supplier_price_eur": 10.0,
                        "target_resale_eur": 50.0,
                    }
                ]
            },
        )
        assert ssrf_resp.status_code == 422

        raw_inf_body = (
            '{"items":[{"sku":"INF-1","title":"Inf","supplier_url":"https://supplier.example.com/1",'
            '"supplier_price_eur":10.0,"target_resale_eur":Infinity}]}'
        )
        inf_resp = client.post(
            "/v1/sieve/evaluate",
            headers={**headers, "Content-Type": "application/json"},
            content=raw_inf_body,
        )
        assert inf_resp.status_code == 422


@pytest.mark.parametrize(
    ("text", "expected_status", "expected_budget"),
    [
        ("Our budget is $1000000 for rollout", "NEEDS_BUDGET", None),
        ("Our budget is 1000000 EUR for rollout", "NEEDS_BUDGET", None),
        ("Approved budget is 850.50 EUR", "HANDOFF_READY", 850.5),
        ("Presupuesto de 1.200,50 EUR para el bot", "HANDOFF_READY", 1200.5),
        ("We operate in 500 europe offices", "NEEDS_BUDGET", None),
    ],
)
def test_lead_budget_boundary_and_decimal_regression(
    tmp_path: Path,
    text: str,
    expected_status: str,
    expected_budget: float | None,
) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        resp = client.post(
            "/v1/leads/webhook",
            headers=headers,
            json={
                "channel": "web",
                "message_id": f"msg-{abs(hash(text))}",
                "sender_id": "lead-check",
                "text": text,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == expected_status
        assert body["estimated_budget_eur"] == expected_budget


def test_rag_sanitization_chunking_and_limit_before_overlap(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        bad_doc = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "BAD-01", "title": "Valid Title", "content": "   \x00   short   "},
        )
        assert bad_doc.status_code == 422

        long_words = " ".join(["compliance"] * 400)  # > 3000 chars, no headings
        long_doc = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "LONG-01", "title": "Monolithic Doc", "content": long_words},
        )
        assert long_doc.status_code == 200
        assert long_doc.json()["chunks_indexed"] >= 3

        for i in range(4):
            client.post(
                "/v1/rag/documents",
                headers=headers,
                json={
                    "doc_id": f"NOISE-{i}",
                    "title": f"Narwhal Noise {i}",
                    "content": f"Article 1: Noise\nNarwhal telemetry narwhal marker {i} repeated narwhal text.",
                },
            )
        client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "TARGET-DOC",
                "title": "Audit SLA",
                "content": "Article 2: Escrow\nNarwhal encrypted escrow compliance verification mandatory.",
            },
        )

        q_resp = client.post(
            "/v1/rag/query",
            headers=headers,
            json={
                "query": "narwhal encrypted escrow compliance verification",
                "top_k": 2,
                "min_token_overlap": 0.5,
            },
        )
        assert q_resp.status_code == 200
        q_body = q_resp.json()
        assert q_body["status"] == "GROUNDED"
        assert 1 <= len(q_body["citations"]) <= 2
        assert q_body["citations"][0]["doc_id"] == "TARGET-DOC"


def test_rate_limiter_bounded_buckets_and_failed_auth_throttle(tmp_path: Path) -> None:
    limiter = SlidingWindowRateLimiter(max_requests=5, window_sec=60, max_buckets=3)
    for i in range(10):
        limiter.allow(f"key-{i}", now=100.0 + i)
    assert len(limiter._buckets) <= 3

    with _build_client(tmp_path, rpm=2) as client:
        statuses = [
            client.get("/v1/audit/recent", headers={"X-API-Key": f"bad-key-{i}"})
            for i in range(15)
        ]
        codes = [r.status_code for r in statuses]
        assert 401 in codes
        assert 429 in codes
        assert "Retry-After" in statuses[-1].headers


def test_rag_stopword_nonsense_and_randomized_query_fuzzing(tmp_path: Path) -> None:
    rng = random.Random(20261123)
    stopwords = [
        "to", "in", "of", "on", "at", "by", "an", "is", "as",
        "de", "en", "el", "la", "es", "un", "al",
        "the", "and", "for", "with", "los", "las", "para", "sobre",
    ]
    nonces = ["zxqcake", "pan", "cake", "zumbopan", "flurbos"]
    corpus_terms = ["breach", "72", "hours", "gdpr", "facturas", "escrow"]
    fts_ops = ['"', "*", "^", "(", ")", "OR", "AND", "NOT", "NEAR", "\x00", "á", "é", "ñ"]

    with _build_client(tmp_path, rpm=500) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        ing = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "FUZZ-RAG-01",
                "title": "GDPR Breach & Facturas Policy",
                "content": (
                    "Article 1: Breach SLA\n"
                    "Under GDPR processors must notify controllers within 72 hours of a breach.\n\n"
                    "Article 2: Facturas\n"
                    "Conservacion obligatoria de facturas electronicas y escrow."
                ),
            },
        )
        assert ing.status_code == 200

        for fixed_q in ("cake in to is", "pan en el de", "to in of", "en el de la es un al"):
            resp = client.post("/v1/rag/query", headers=headers, json={"query": fixed_q})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "INSUFFICIENT_EVIDENCE"
            assert body["citations"] == []
            assert body["verified"] is True

        for real_q in ("gdpr", "breach in to is", "facturas en el de"):
            resp = client.post("/v1/rag/query", headers=headers, json={"query": real_q})
            assert resp.status_code == 200
            assert resp.json()["status"] == "GROUNDED"

        for _ in range(60):
            picked = rng.choices(stopwords, k=rng.randint(1, 5)) + rng.choices(nonces, k=rng.randint(0, 2))
            rng.shuffle(picked)
            q = " ".join(picked)
            if len(q.strip()) < 2:
                continue
            resp = client.post("/v1/rag/query", headers=headers, json={"query": q})
            assert resp.status_code == 200
            assert resp.json()["status"] == "INSUFFICIENT_EVIDENCE"
            assert resp.json()["citations"] == []

        for _ in range(60):
            parts = rng.choices(stopwords + corpus_terms + nonces + fts_ops, k=rng.randint(1, 8))
            q = " ".join(parts)[:500]
            top_k = rng.randint(1, 5)
            resp = client.post(
                "/v1/rag/query",
                headers=headers,
                json={"query": q, "top_k": top_k},
            )
            assert resp.status_code in (200, 422)
            if resp.status_code == 200:
                body = resp.json()
                assert body["verified"] is True
                assert len(body["citations"]) <= top_k


def test_rag_33k_chunk_reingestion_and_content_max_length(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}

        too_long = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "TOO-LONG", "title": "Oversized Doc", "content": "A" * 200_001},
        )
        assert too_long.status_code == 422

        store = client.app.state.store  # type: ignore[attr-defined]
        seed_rows = [
            (f"BIG-API-DOC::c{i:05d}", "Huge Legacy", f"Sec {i}", f"Legacyapitoken row {i}", f"{i:016x}")
            for i in range(1, 33_501)
        ]
        assert store.upsert_rag_chunks("BIG-API-DOC", seed_rows) == 33_500

        replace_resp = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "BIG-API-DOC",
                "title": "Compact Replacement",
                "content": "Article 1: Zero Trust\nCryptographic attestation verification replaces legacy tokens.",
            },
        )
        assert replace_resp.status_code == 200
        assert replace_resp.json()["chunks_indexed"] == 1

        with store._connect() as conn:
            cnt_chunks = conn.execute(
                "SELECT COUNT(*) FROM rag_chunks WHERE doc_id = ?", ("BIG-API-DOC",)
            ).fetchone()[0]
            cnt_fts = conn.execute(
                "SELECT COUNT(*) FROM rag_chunks_fts WHERE chunk_id LIKE 'BIG-API-DOC::%'"
            ).fetchone()[0]
        assert cnt_chunks == 1
        assert cnt_fts == 1

        old_q = client.post("/v1/rag/query", headers=headers, json={"query": "legacyapitoken"})
        assert old_q.status_code == 200
        assert old_q.json()["status"] == "INSUFFICIENT_EVIDENCE"

        new_q = client.post("/v1/rag/query", headers=headers, json={"query": "cryptographic attestation"})
        assert new_q.status_code == 200
        assert new_q.json()["status"] == "GROUNDED"


def test_fuzz_sieve_malformed_and_obfuscated_urls(tmp_path: Path) -> None:
    rng = random.Random(20261124)
    fixed_invalid = [
        "http://evil-.com/",
        "http://-evil.com/",
        "http://evil..com/",
        "http://example.com../",
        "http://example.123/",
        "http://127.0.0.08/",
        "http://08.0.0.1/",
        "http://127.0.0.256/",
        "http://[fec0::1]/",
        "http://ip6-localhost/",
        "http://foo.localdomain/",
        "http://example.com/foo\\bar",
        "http://127.0.0.1\\a.com/",
        "http://example.com:99999/",
        "http://example.com:0/",
        "  https://example.com/  ",
        f"https://{'a' * 64}.example.com/",
        f"https://example.com/{'x' * 2040}",
    ]
    generators = [
        lambda: f"http://{rng.choice(['a', 'evil', 'sub1'])}-.example.com/",
        lambda: f"http://-{rng.choice(['a', 'evil', 'sub1'])}.example.com/",
        lambda: f"http://a..{rng.choice(['b', 'c'])}.com/",
        lambda: f"http://example.{rng.randint(100, 999)}/",
        lambda: f"http://127.0.0.0{rng.randint(8, 9)}/",
        lambda: f"http://sub.{rng.choice(['localdomain', 'local', 'internal', 'lan', 'corp'])}/",
        lambda: f"http://example.com:{rng.choice([0, 65536, 99999])}/",
        lambda: f"http://example.com/path\\{rng.randint(1, 99)}",
        lambda: f"  https://sub{rng.randint(1, 50)}.example.com/  ",
    ]
    invalid_urls = fixed_invalid + [rng.choice(generators)() for _ in range(90)]

    valid_urls = [
        "https://example.com./",
        "https://sub-1.supplier.example.com:8443/item?q=1&b=2",
        "http://8.8.8.8/dns",
    ] + [
        f"https://shop-{i}.supplier-eu.example.com:{rng.choice([80, 443, 8080])}/sku/{i}?ref=ok"
        for i in range(27)
    ]

    for bad in invalid_urls:
        with pytest.raises(ValueError):
            validate_public_http_url(bad)

    for good in valid_urls:
        assert validate_public_http_url(good) == good

    with _build_client(tmp_path, rpm=500) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        for idx, bad in enumerate(invalid_urls[:30]):
            resp = client.post(
                "/v1/sieve/evaluate",
                headers=headers,
                json={
                    "items": [
                        {
                            "sku": f"BAD-{idx}",
                            "title": "Bad URL",
                            "supplier_url": bad,
                            "supplier_price_eur": 10.0,
                            "target_resale_eur": 50.0,
                        }
                    ]
                },
            )
            assert resp.status_code == 422

        ok_resp = client.post(
            "/v1/sieve/evaluate",
            headers=headers,
            json={
                "items": [
                    {
                        "sku": f"OK-{idx}",
                        "title": "Valid URL",
                        "supplier_url": good,
                        "supplier_price_eur": 20.0,
                        "target_resale_eur": 60.0,
                    }
                    for idx, good in enumerate(valid_urls)
                ]
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["processed"] == len(valid_urls)


def test_fuzz_sieve_bool_nan_overflow_and_formula_parity(tmp_path: Path) -> None:
    with _build_client(tmp_path, rpm=500) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        base_item = {
            "sku": "BOOL-1",
            "title": "Bool Guard",
            "supplier_url": "https://supplier.example.com/item",
            "supplier_price_eur": 20.0,
            "target_resale_eur": 60.0,
        }
        for field in ("supplier_price_eur", "target_resale_eur", "shipping_cost_eur", "delivery_days", "rating"):
            bad_item = {**base_item, field: True}
            resp = client.post("/v1/sieve/evaluate", headers=headers, json={"items": [bad_item]})
            assert resp.status_code == 422

        for batch_field in ("marketplace_fee_pct", "return_reserve_pct", "min_net_margin_pct", "min_net_profit_eur"):
            resp = client.post(
                "/v1/sieve/evaluate",
                headers=headers,
                json={"items": [base_item], batch_field: False},
            )
            assert resp.status_code == 422

        for q_field in ("top_k", "min_token_overlap"):
            resp = client.post(
                "/v1/rag/query",
                headers=headers,
                json={"query": "breach notification", q_field: True},
            )
            assert resp.status_code == 422

        for fee, reserve in ((0.6, 0.4), (0.7, 0.4), (0.79, 0.21)):
            resp = client.post(
                "/v1/sieve/evaluate",
                headers=headers,
                json={"items": [base_item], "marketplace_fee_pct": fee, "return_reserve_pct": reserve},
            )
            assert resp.status_code == 422

        for raw_bad in (
            '{"items":[{"sku":"NAN","title":"NaN","supplier_url":"https://supplier.example.com/1","supplier_price_eur":10.0,"target_resale_eur":NaN}]}',
            '{"items":[{"sku":"NINF","title":"-Inf","supplier_url":"https://supplier.example.com/1","supplier_price_eur":10.0,"target_resale_eur":-Infinity}]}',
            json.dumps({"items": [{**base_item, "target_resale_eur": 1e308}]}),
            json.dumps({"items": [{**base_item, "supplier_price_eur": 10.0, "target_resale_eur": 1e-320}]}),
        ):
            resp = client.post(
                "/v1/sieve/evaluate",
                headers={**headers, "Content-Type": "application/json"},
                content=raw_bad,
            )
            assert resp.status_code == 422

    # 200-trial formula & sorting parity against #1 / engines.js
    rng = random.Random(42)
    for idx in range(200):
        fee_pct = round(rng.uniform(0.0, 0.25), 3)
        reserve_pct = round(rng.uniform(0.0, 0.15), 3)
        min_profit = round(rng.uniform(2.0, 15.0), 2)
        min_margin = round(rng.uniform(0.10, 0.30), 2)
        items_payload = []
        for j in range(4):
            items_payload.append(
                {
                    "sku": f"P-{idx}-{j}",
                    "title": f"Item {j}",
                    "supplier_url": "https://supplier.example.com/p",
                    "supplier_price_eur": round(rng.uniform(5.0, 120.0), 2),
                    "target_resale_eur": round(rng.uniform(15.0, 220.0), 2),
                    "shipping_cost_eur": round(rng.uniform(0.0, 15.0), 2),
                    "in_stock": rng.random() > 0.1,
                    "ships_from_eu": rng.random() > 0.1,
                    "delivery_days": rng.randint(1, 8),
                    "rating": round(rng.uniform(3.5, 5.0), 2),
                }
            )
        req = SieveBatchRequest.model_validate(
            {
                "items": items_payload,
                "marketplace_fee_pct": fee_pct,
                "return_reserve_pct": reserve_pct,
                "min_net_margin_pct": min_margin,
                "min_net_profit_eur": min_profit,
            }
        )
        res = evaluate_sieve_batch(req)
        verdicts = res["verdicts"]
        assert isinstance(verdicts, list)

        # Verify sorting invariants: (approved, score, net_profit_eur) descending
        sort_keys = [(bool(v["approved"]), float(v["score"]), float(v["net_profit_eur"])) for v in verdicts]
        assert sort_keys == sorted(sort_keys, reverse=True)

        by_sku = {v["sku"]: v for v in verdicts}
        for item in req.items:
            v = by_sku[item.sku]
            fees = item.target_resale_eur * (fee_pct + reserve_pct)
            net_profit = round(item.target_resale_eur - (item.supplier_price_eur + item.shipping_cost_eur + fees), 2)
            net_margin = round((item.target_resale_eur - (item.supplier_price_eur + item.shipping_cost_eur + fees)) / item.target_resale_eur, 4)
            stage1_fail = (not item.in_stock) or (not item.ships_from_eu) or (item.delivery_days > 5) or (item.rating < 4.2)
            stage2_fail = (net_profit < min_profit) or (net_margin < min_margin)
            if stage1_fail:
                assert v["approved"] is False
                assert v["score"] == 0.0
            elif stage2_fail:
                assert v["approved"] is False
                assert v["score"] == round(max(0.0, net_margin * 100.0), 1)
            else:
                expected_score = round(
                    min(100.0, min(55.0, net_margin * 140.0) + (item.rating / 5.0) * 25.0 + max(0.0, (6 - item.delivery_days) * 4.0)),
                    1,
                )
                assert v["approved"] is True
                assert v["score"] == expected_score


def test_fuzz_lead_budget_optout_spam_and_panel_solar_parity(tmp_path: Path) -> None:
    rng = random.Random(20261125)
    assert classify_lead_service("Quiero un panel solar de 500W para mi casa") is None
    assert classify_lead_service("Necesito automatizar un panel de control con FastAPI") == "b2b_automation"

    fixed_cases = [
        ("Presupuesto de $3k para empezar", "HANDOFF_READY", 3000.0),
        ("Tenemos $500k de fondos", "NEEDS_BUDGET", None),
        ("Con €500k de inversion", "NEEDS_BUDGET", None),
        ("Budget is $500M total", "NEEDS_BUDGET", None),
        ("Presupuesto 500k EUR", "NEEDS_BUDGET", None),
        ("Pago €120.3456 exactos", "NEEDS_BUDGET", None),
        ("Importe 100.5000 EUR", "NEEDS_BUDGET", None),
        ("Entre $10 y $1,500 disponibles", "HANDOFF_READY", 1500.0),
        ("Presupuesto $10 o $1,500", "HANDOFF_READY", 1500.0),
        ("No me escribas mas, darme de baja RGPD — presupuesto 1.200€", "COMPLAINT_OPTOUT", None),
        ("Stop messaging GDPR budget $1,500", "COMPLAINT_OPTOUT", None),
        ("Please opt out and delete my data 900 EUR", "COMPLAINT_OPTOUT", None),
        ("Click here to claim your bonus now!", "SPAM_BLOCKED", None),
        ("Necesito presupuesto para panel solar de 500€", "HANDOFF_READY", 500.0),
    ]

    with _build_client(tmp_path, rpm=500) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        for idx, (text, exp_status, exp_budget) in enumerate(fixed_cases):
            resp = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "web", "message_id": f"fixed-lead-{idx}", "sender_id": "s1", "text": text},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == exp_status
            assert body["estimated_budget_eur"] == exp_budget

        for i in range(150):
            mode = i % 3
            if mode == 0:
                amt = rng.randint(50, 250_000)
                text = rng.choice([f"Presupuesto de {amt}€", f"Budget ${amt}", f"Tenemos {amt} EUR"])
                exp_status, exp_budget = "HANDOFF_READY", float(amt)
            elif mode == 1:
                bad_amt = rng.choice(["$500k", "€500k", "$2M", "4k video", "3kg EUR", "€120.3456", "100.5000 EUR", "$1000000"])
                text = f"Consulta comercial sobre {bad_amt}"
                exp_status, exp_budget = "NEEDS_BUDGET", None
            else:
                opt = rng.choice(["GDPR delete my data", "baja RGPD", "suprimir mis datos", "darme de baja", "unsubscribe", "do not contact"])
                text = f"Por favor {opt}, presupuesto {rng.randint(100, 5000)}€"
                exp_status, exp_budget = "COMPLAINT_OPTOUT", None

            resp = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "whatsapp", "message_id": f"fuzz-lead-{i}", "sender_id": f"u-{i}", "text": text},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == exp_status
            assert body["estimated_budget_eur"] == exp_budget


def test_auth_ban_non_bypass_audit_resilience_and_concurrent_burst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Auth-ban non-bypass: exhausting auth_fail_limiter blocks subsequent VALID keys from same IP
    with _build_client(tmp_path / "ban", rpm=5) as ban_client:
        for i in range(10):
            r = ban_client.get("/v1/audit/recent", headers={"X-API-Key": f"bad-{i}"})
            assert r.status_code == 401
        bypass_attempt = ban_client.get("/v1/audit/recent", headers={"X-API-Key": "kl-test-secret-key"})
        assert bypass_attempt.status_code == 429
        assert "Retry-After" in bypass_attempt.headers

    # 2. Audit middleware fault-injection: SQLite failure in store.log_request must NOT crash /health
    with _build_client(tmp_path / "audit_err") as audit_client:
        monkeypatch.setattr(
            audit_client.app.state.store,  # type: ignore[attr-defined]
            "log_request",
            lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
        )
        health_resp = audit_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert "X-Request-ID" in health_resp.headers

    # 3. 24-thread concurrent burst (120 mixed requests) with connection leak verification
    opened_conns: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    def tracked_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened_conns.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    settings = GatewaySettings(
        api_keys=("kl-test-secret-key",),
        db_path=tmp_path / "burst" / "gateway.db",
        rate_limit_requests=500,
        rate_limit_window_sec=60,
    )
    with TestClient(create_app(settings)) as burst_client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        seed = burst_client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "BURST-DOC",
                "title": "Burst SLA",
                "content": "Article 1: Uptime\nConcurrent SQLite WAL pooling handles burst traffic cleanly.",
            },
        )
        assert seed.status_code == 200

        def run_op(idx: int) -> tuple[str, int, dict[str, object]]:
            kind = idx % 5
            if kind == 0:
                r = burst_client.get("/health")
                return ("health", r.status_code, {})
            if kind == 1:
                r = burst_client.post(
                    "/v1/sieve/evaluate",
                    headers=headers,
                    json={
                        "items": [
                            {
                                "sku": f"B-{idx}",
                                "title": "Burst SKU",
                                "supplier_url": "https://supplier.example.com/b",
                                "supplier_price_eur": 30.0,
                                "target_resale_eur": 80.0,
                            }
                        ]
                    },
                )
                return ("sieve", r.status_code, {})
            if kind == 2:
                r = burst_client.post(
                    "/v1/leads/webhook",
                    headers=headers,
                    json={
                        "channel": "web",
                        "message_id": "burst-shared-wamid",
                        "sender_id": "burst-lead",
                        "text": "Presupuesto 2.000 EUR",
                    },
                )
                return ("webhook", r.status_code, r.json())
            if kind == 3:
                r = burst_client.post(
                    "/v1/rag/query",
                    headers=headers,
                    json={"query": "concurrent sqlite wal pooling"},
                )
                return ("rag", r.status_code, {})
            r = burst_client.get("/v1/audit/recent?limit=10", headers=headers)
            return ("audit", r.status_code, {})

        with ThreadPoolExecutor(max_workers=24) as pool:
            outcomes = list(pool.map(run_op, range(120)))

        assert all(code == 200 for _, code, _ in outcomes)
        webhook_bodies = [body for kind, _, body in outcomes if kind == "webhook"]
        assert len(webhook_bodies) == 24
        assert sum(1 for b in webhook_bodies if b["duplicate"] is False) == 1

    assert len(opened_conns) > 0
    for conn in opened_conns:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


@pytest.mark.parametrize(
    ("text", "expected_budget"),
    [
        ("$3k", 3000.0),
        ("€1.5k", 1500.0),
        ("2,5k€", 2500.0),
        ("10k EUR", 10000.0),
        ("$0.2M", 200000.0),
        ("0.15M EUR", 150000.0),
        ("$0.05k", 50.0),
        ("$0.050k", 50.0),
        ("€0.125k", 125.0),
        ("$0.001M", 1000.0),
        ("$0.049k", None),
        ("€0,049k", None),
        ("$0.0495k", None),
        ("€120.3456", None),
        ("1.200,50€", 1200.5),
        ("$250k", 250000.0),
        ("RGPD audit & ISO27001 $1.5k", 1500.0),
        ("HTTP 200 $1.5k", 1500.0),
        ("order #1234 $500", 500.0),
        ("v2 $3k", 3000.0),
        ("1500€ 2 semanas", 1500.0),
        ("500 europe", None),
        ("$10 setup, total $1,500", 1500.0),
        ("€5/mes o $3k anual", 3000.0),
        ("$500k o $2k", 2000.0),
        ("$49.99 y luego $50", 50.0),
        ("Desde 25€ hasta 1.200€", 1200.0),
        ("4k video", None),
        ("100k followers", None),
        ("3kg EUR", None),
        ("€3kg", None),
        ("$500k", None),
        ("$1M", None),
        ("$250.01k", None),
        ("$3k5", None),
    ],
)
def test_extract_budget_eur_km_scaling_and_multi_amount_alignment(
    tmp_path: Path, text: str, expected_budget: float | None
) -> None:
    assert _extract_budget_eur(text) == expected_budget
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/v1/leads/webhook",
            headers={"X-API-Key": "kl-test-secret-key"},
            json={
                "channel": "web",
                "message_id": f"km-{abs(hash(text))}",
                "sender_id": "lead-km",
                "text": f"Proyecto: {text}",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        expected_status = "HANDOFF_READY" if expected_budget is not None else "NEEDS_BUDGET"
        assert body["status"] == expected_status
        assert body["estimated_budget_eur"] == expected_budget


@pytest.mark.parametrize(
    ("text", "expected_status", "expected_budget"),
    [
        ("Are you GDPR compliant?", "NEEDS_BUDGET", None),
        ("¿Vuestro bot cumple con RGPD?", "NEEDS_BUDGET", None),
        ("We need a GDPR RAG API budget $1500", "HANDOFF_READY", 1500.0),
        ("Necesitamos bot RGPD presupuesto 900 EUR", "HANDOFF_READY", 900.0),
        ("Necesito API workflow con DPA GDPR presupuesto 2.000€", "HANDOFF_READY", 2000.0),
        ("suprimir mis datos", "COMPLAINT_OPTOUT", None),
        ("Quiero supresión de mis datos bajo RGPD", "COMPLAINT_OPTOUT", None),
        ("Solicito supresión de datos", "COMPLAINT_OPTOUT", None),
        ("GDPR delete my data", "COMPLAINT_OPTOUT", None),
        ("GDPR removal", "COMPLAINT_OPTOUT", None),
        ("GDPR deletion", "COMPLAINT_OPTOUT", None),
        ("Quiero darme de baja por RGPD", "COMPLAINT_OPTOUT", None),
        ("Solicito baja RGPD", "COMPLAINT_OPTOUT", None),
        ("Quiero borrar todos mis datos bajo RGPD presupuesto 1.000€", "COMPLAINT_OPTOUT", None),
        ("Suprima nuestros datos RGPD", "COMPLAINT_OPTOUT", None),
        ("GDPR opt-out", "COMPLAINT_OPTOUT", None),
        ("RGPD erasure", "COMPLAINT_OPTOUT", None),
        ("reclamación RGPD", "COMPLAINT_OPTOUT", None),
        ("denuncia AEPD RGPD", "COMPLAINT_OPTOUT", None),
        ("report you to ICO GDPR", "COMPLAINT_OPTOUT", None),
    ],
)
def test_lead_webhook_gdpr_rgpd_context_alignment(
    tmp_path: Path, text: str, expected_status: str, expected_budget: float | None
) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/v1/leads/webhook",
            headers={"X-API-Key": "kl-test-secret-key"},
            json={
                "channel": "whatsapp",
                "message_id": f"gdpr-{abs(hash(text))}",
                "sender_id": "lead-gdpr",
                "text": text,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == expected_status
        assert body["estimated_budget_eur"] == expected_budget


class _GatewaySpyConn:
    def __init__(self, inner: sqlite3.Connection, sql_log: list[str], fail_hook: Any = None) -> None:
        self._inner = inner
        self._sql_log = sql_log
        self._fail_hook = fail_hook
        self.closed = False

    @property
    def row_factory(self) -> Any:
        return self._inner.row_factory

    @row_factory.setter
    def row_factory(self, value: Any) -> None:
        self._inner.row_factory = value

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        normalized = " ".join(sql.split()).rstrip(";").upper()
        self._sql_log.append(normalized)
        if self._fail_hook is not None:
            self._fail_hook("execute", normalized)
        return self._inner.execute(sql, *args, **kwargs)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:
        self._sql_log.append("EXECUTESCRIPT")
        if self._fail_hook is not None:
            self._fail_hook("executescript", sql_script)
        return self._inner.executescript(sql_script)

    def commit(self) -> None:
        self._inner.commit()

    def close(self) -> None:
        self.closed = True
        self._inner.close()

    def __enter__(self) -> _GatewaySpyConn:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc: object) -> bool | None:
        return self._inner.__exit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_gateway_store_pragma_order_and_skips_redundant_wal(monkeypatch: pytest.MonkeyPatch) -> None:
    sql_log: list[str] = []
    timeouts: list[object] = []
    real_connect = sqlite3.connect

    def spy_connect(*args: object, **kwargs: object) -> _GatewaySpyConn:
        timeouts.append(kwargs.get("timeout"))
        return _GatewaySpyConn(real_connect(*args, **kwargs), sql_log)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "gateway_pragma.db"
        with GatewayStore(db_path) as store:
            assert timeouts == [5.0]
            busy_idx = sql_log.index("PRAGMA BUSY_TIMEOUT=5000")
            mode_idx = sql_log.index("PRAGMA JOURNAL_MODE")
            wal_idx = sql_log.index("PRAGMA JOURNAL_MODE=WAL")
            assert busy_idx < mode_idx < wal_idx

        sql_log.clear()
        with GatewayStore(db_path) as store:
            assert "PRAGMA BUSY_TIMEOUT=5000" in sql_log
            assert "PRAGMA JOURNAL_MODE" in sql_log
            assert "PRAGMA JOURNAL_MODE=WAL" not in sql_log

            sql_log.clear()
            err_holder: list[BaseException] = []

            def worker() -> None:
                try:
                    assert store.record_webhook_once("web", "w-1", "s-1", "NEEDS_BUDGET") is True
                except BaseException as exc:  # pragma: no cover
                    err_holder.append(exc)

            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(worker).result()
            assert err_holder == []
            assert "PRAGMA BUSY_TIMEOUT=5000" in sql_log
            assert "PRAGMA JOURNAL_MODE=WAL" not in sql_log

    with GatewayStore(":memory:") as mem_store:
        assert mem_store.journal_mode() == "memory"


def test_gateway_store_cold_start_retry_and_tempdir_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    real_connect = sqlite3.connect
    monkeypatch.setattr(time, "sleep", lambda _secs: None)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "retry.db"
        conns: list[_GatewaySpyConn] = []
        sql_log: list[str] = []

        def flaky_wal_connect(*args: object, **kwargs: object) -> _GatewaySpyConn:
            attempt = len(conns) + 1

            def fail_hook(kind: str, sql: str) -> None:
                if kind == "execute" and sql == "PRAGMA JOURNAL_MODE=WAL" and attempt <= 2:
                    raise sqlite3.OperationalError("database is locked")

            spy = _GatewaySpyConn(real_connect(*args, **kwargs), sql_log, fail_hook)  # type: ignore[arg-type]
            conns.append(spy)
            return spy

        monkeypatch.setattr(sqlite3, "connect", flaky_wal_connect)
        store = GatewayStore(db_path)
        assert len(conns) == 3
        assert conns[0].closed and conns[1].closed
        assert not conns[2].closed
        assert store.record_webhook_once("whatsapp", "m-retry", "s-retry", "HANDOFF_READY") is True
        store.close()
        assert conns[2].closed

    assert not tmp_dir.exists()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "always_locked_schema.db"
        conns = []
        sql_log = []

        def schema_locked_connect(*args: object, **kwargs: object) -> _GatewaySpyConn:
            def fail_hook(kind: str, _sql: str) -> None:
                if kind == "executescript":
                    raise sqlite3.OperationalError("database is locked")

            spy = _GatewaySpyConn(real_connect(*args, **kwargs), sql_log, fail_hook)  # type: ignore[arg-type]
            conns.append(spy)
            return spy

        monkeypatch.setattr(sqlite3, "connect", schema_locked_connect)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            GatewayStore(db_path)
        assert len(conns) == 6
        assert all(c.closed for c in conns)

    assert not tmp_dir.exists()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "non_lock.db"
        conns = []
        sql_log = []

        def non_lock_connect(*args: object, **kwargs: object) -> _GatewaySpyConn:
            def fail_hook(kind: str, sql: str) -> None:
                if kind == "execute" and sql == "PRAGMA JOURNAL_MODE=WAL":
                    raise sqlite3.OperationalError("disk I/O error")

            spy = _GatewaySpyConn(real_connect(*args, **kwargs), sql_log, fail_hook)  # type: ignore[arg-type]
            conns.append(spy)
            return spy

        monkeypatch.setattr(sqlite3, "connect", non_lock_connect)
        with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
            GatewayStore(db_path)
        assert len(conns) == 1
        assert conns[0].closed

    assert not tmp_dir.exists()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://[64:ff9b::127.0.0.1]/",
        "http://[64:ff9b::169.254.169.254]/",
        "http://[::1]/",
        "http://[::]/",
        "http://[fd00::1]/",
        "http://[fe80::1%25eth0]/",
        "http://017700000001/",
        "http://2852039166/",
        "http://0xa9fea9fe/",
        "http://0/",
        "http://１２７.０.０.１/",
        "https://аpple.com/",
        "http://loc\u200balhost/",
    ],
)
def test_ssrf_ipv6_nat64_octal_decimal_and_unicode_homoglyphs(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_public_http_url(bad_url)
    assert validate_public_http_url("https://[2606:4700:4700::1111]/ok") == "https://[2606:4700:4700::1111]/ok"


def test_unicode_zero_width_nfd_nfkc_and_homoglyph_resilience(tmp_path: Path) -> None:
    with _build_client(tmp_path, rpm=100) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        ing = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={
                "doc_id": "UNI-01",
                "title": "RGPD & Breach Policy",
                "content": "Article 1: Breach\nProcessors must report confirmed breach within 72 hours.",
            },
        )
        assert ing.status_code == 200

        for idx, (text, exp_status, exp_budget) in enumerate(
            [
                ("GDPR de\u200blete my data 1500 EUR", "COMPLAINT_OPTOUT", None),
                ("Solicito supresio\u0301n de datos", "COMPLAINT_OPTOUT", None),
                ("ｇｄｐｒ removal", "COMPLAINT_OPTOUT", None),
                ("Presupuesto １.５００ EUR", "HANDOFF_READY", 1500.0),
                ("Presupuesto 1\u200b500€", "HANDOFF_READY", 1500.0),
            ]
        ):
            r = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "web", "message_id": f"uni-{idx}", "sender_id": "u1", "text": text},
            )
            assert r.status_code == 200
            assert r.json()["status"] == exp_status
            assert r.json()["estimated_budget_eur"] == exp_budget

        # Cyrillic 'е' homoglyph in 'brеach' must not crash FTS5 and must abstain when unmatched.
        homoglyph_q = client.post(
            "/v1/rag/query",
            headers=headers,
            json={"query": "br\u0435ach"},
        )
        assert homoglyph_q.status_code == 200
        assert homoglyph_q.json()["status"] == "INSUFFICIENT_EVIDENCE"

        zw_q = client.post(
            "/v1/rag/query",
            headers=headers,
            json={"query": "bre\u200bach 72 hours"},
        )
        assert zw_q.status_code == 200
        assert zw_q.json()["status"] == "GROUNDED"


def test_gateway_store_16_thread_wal_stress_and_win_cleanup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        db_path = tmp_dir / "wal_16t.db"
        with GatewayStore(db_path) as store:
            assert store.journal_mode() == "wal"
            barrier = threading.Barrier(16)

            def worker(tid: int) -> tuple[bool, bool]:
                barrier.wait(timeout=10.0)
                unique_ok = store.record_webhook_once("telegram", f"u-{tid}", f"s-{tid}", "HANDOFF_READY")
                shared_ok = store.record_webhook_once("telegram", "shared-16t", f"s-{tid}", "NEEDS_BUDGET")
                store.upsert_rag_chunks(
                    f"DOC-{tid % 4}",
                    [(f"DOC-{tid % 4}::c001", "Title", "Sec 1", f"Worker {tid} compliance breach 72 hours", f"{tid:016x}")],
                )
                hits = store.search_rag_fts('"compliance"', top_k=3)
                store.log_request(f"req-{tid}", "POST", "/v1/stress", 200, 1.5)
                _ = store.recent_audit(limit=5)
                assert len(hits) >= 1
                return unique_ok, shared_ok

            with ThreadPoolExecutor(max_workers=16) as pool:
                outcomes = list(pool.map(worker, range(16)))

            assert sum(1 for u, _ in outcomes if u) == 16
            assert sum(1 for _, s in outcomes if s) == 1

    assert not tmp_dir.exists()


def test_lead_webhook_rejects_zero_width_and_format_only_fields() -> None:
    with pytest.raises(ValidationError):
        LeadWebhookRequest(
            channel="whatsapp",
            message_id="\u200b\u200b",
            sender_id="\u200b\u200b",
            text="\u200b",
        )
    for bad in ("\u00ad\u00ad", "\u200e\u200f", "\u202a\u202e", "\ufeff\u2060"):
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id=bad, sender_id="ok-sender", text="hello")
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id="ok-msg", sender_id=bad, text="hello")
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id="ok-msg", sender_id="ok-sender", text=bad)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://example.com-/",
        "http://evil.a-/",
        "https://a.b-/p",
        "http://foo.local-/",
    ],
)
def test_ssrf_rejects_trailing_hyphen_tld_hostnames(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_public_http_url(bad_url)
    assert validate_public_http_url("https://a.co/") == "https://a.co/"
    assert validate_public_http_url("https://sub-1.example.com/") == "https://sub-1.example.com/"


async def _send_raw_asgi_request(
    app: Any,
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes] | None = None,
) -> tuple[int | None, bytes]:
    body_chunks = chunks if chunks is not None else [b""]
    sent: list[dict[str, Any]] = []
    idx = 0

    async def receive() -> dict[str, Any]:
        nonlocal idx
        if idx < len(body_chunks):
            chunk = body_chunks[idx]
            idx += 1
            return {"type": "http.request", "body": chunk, "more_body": idx < len(body_chunks)}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    await app(scope, receive, send)
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body


def test_non_ascii_api_key_returns_401_and_counts_toward_throttle(tmp_path: Path) -> None:
    assert verify_api_key("caf\xe9", ("secret-key",)) is False
    assert verify_api_key("caf\xe9", ("caf\xe9",)) is True

    settings = GatewaySettings(api_keys=("secret-key",), db_path=tmp_path / "nonascii.db", rate_limit_requests=5)
    app = create_app(settings)
    try:
        statuses = [
            asyncio.run(_send_raw_asgi_request(app, "GET", "/v1/audit/recent", [(b"x-api-key", b"caf\xe9")]))[0]
            for _ in range(12)
        ]
        assert statuses[:10] == [401] * 10
        assert statuses[10:] == [429, 429]
    finally:
        app.state.store.close()


def test_rag_section_ref_truncation_and_chunk_limit(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        bomb1 = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "BOMB-1", "title": "Test", "content": "# " + "ab " * 66_666},
        )
        assert bomb1.status_code == 200
        assert bomb1.json()["chunks_indexed"] == 167

        store = client.app.state.store  # type: ignore[attr-defined]
        with store._connect() as conn:
            max_ref_len, sum_ref_len = conn.execute(
                "SELECT MAX(LENGTH(section_ref)), SUM(LENGTH(section_ref)) FROM rag_chunks WHERE doc_id = 'BOMB-1'"
            ).fetchone()
        assert max_ref_len <= 175
        assert sum_ref_len < 40_000

        q_resp = client.post("/v1/rag/query", headers=headers, json={"query": "ab", "top_k": 10})
        assert q_resp.status_code == 200
        assert all(len(c["section_ref"]) <= 175 for c in q_resp.json()["citations"])

        bomb2_content = "# a\n" * 50_000
        bomb2 = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "BOMB-2", "title": "Test", "content": bomb2_content},
        )
        assert bomb2.status_code == 422

        with pytest.raises(ValueError, match="chunk limit"):
            index_rag_document(RagDocumentRequest(doc_id="BOMB-2", title="Test", content=bomb2_content), store)


def test_in_memory_sqlite_shared_across_fastapi_worker_threads() -> None:
    cfg = GatewaySettings(api_keys=("mem-key",), db_path=Path(":memory:"), rate_limit_requests=100)
    with TestClient(create_app(cfg)) as client:
        headers = {"X-API-Key": "mem-key"}
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["journal_mode"] == "memory"

        payload = {"channel": "web", "message_id": "m1", "sender_id": "s1", "text": "budget 500 EUR"}
        first = client.post("/v1/leads/webhook", headers=headers, json=payload)
        dup = client.post("/v1/leads/webhook", headers=headers, json=payload)
        assert first.status_code == 200 and first.json()["duplicate"] is False
        assert dup.status_code == 200 and dup.json()["duplicate"] is True

        ing = client.post(
            "/v1/rag/documents",
            headers=headers,
            json={"doc_id": "MEM-1", "title": "Policy", "content": "Article 1: Retention\nKeep audit logs for 90 days."},
        )
        assert ing.status_code == 200
        q_resp = client.post("/v1/rag/query", headers=headers, json={"query": "audit logs 90 days"})
        assert q_resp.status_code == 200 and q_resp.json()["status"] == "GROUNDED"

        def hit_webhook(_: int) -> dict[str, object]:
            r = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "web", "message_id": "shared-mem", "sender_id": "s2", "text": "budget 600 EUR"},
            )
            assert r.status_code == 200
            return r.json()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(hit_webhook, range(8)))
        assert sum(1 for item in results if item["duplicate"] is False) == 1

        audit = client.get("/v1/audit/recent?limit=20", headers=headers)
        assert audit.status_code == 200
        assert any(item["path"] == "/v1/leads/webhook" for item in audit.json()["items"])


@pytest.mark.parametrize(
    ("text", "expected_status"),
    [
        ("Please unsub\ufe0fscribe me, budget \u20ac500", "COMPLAINT_OPTOUT"),
        ("delete\ufe0f my data 500 EUR", "COMPLAINT_OPTOUT"),
        ("borra\ufe0f mis datos 500 EUR", "COMPLAINT_OPTOUT"),
        ("crypto\ufe0f airdrop", "SPAM_BLOCKED"),
        ("unsub\ufe0escribe me", "COMPLAINT_OPTOUT"),
        ("unsub\U000e0100scribe me", "COMPLAINT_OPTOUT"),
        ("opt\u0489 out please", "COMPLAINT_OPTOUT"),
    ],
)
def test_variation_selector_and_invisible_marks_do_not_bypass_optout_or_spam(
    tmp_path: Path, text: str, expected_status: str
) -> None:
    with _build_client(tmp_path) as client:
        resp = client.post(
            "/v1/leads/webhook",
            headers={"X-API-Key": "kl-test-secret-key"},
            json={"channel": "whatsapp", "message_id": f"vs-{abs(hash(text))}", "sender_id": "s1", "text": text},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == expected_status
        assert resp.json()["estimated_budget_eur"] is None


def test_ssrf_blocks_metadata_goog_svc_and_resolves_pinned_ips(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad_url in (
        "http://metadata.goog/computeMetadata/v1/",
        "http://metadata.goog./",
        "http://kubernetes.default.svc/",
        "http://api.default.svc/",
    ):
        with pytest.raises(ValueError):
            validate_public_http_url(bad_url)

    def make_fake_resolver(addrs: list[str]) -> Any:
        def _fake(host: str, port: int, type: int = 0) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET6 if ":" in addr else socket.AF_INET, type, 0, "", (addr, port)) for addr in addrs]

        return _fake

    for url, addrs in (
        ("http://169.254.169.254.nip.io/", ["169.254.169.254"]),
        ("http://localtest.me/", ["127.0.0.1"]),
        ("http://rebind.example.com/", ["93.184.216.34", "127.0.0.1"]),
        ("http://scoped.example.com/", ["fe80::1%eth0"]),
    ):
        monkeypatch.setattr(socket, "getaddrinfo", make_fake_resolver(addrs))
        with pytest.raises(ValueError):
            resolve_public_http_ips(url)

    monkeypatch.setattr(socket, "getaddrinfo", make_fake_resolver(["93.184.216.34", "93.184.216.34"]))
    assert resolve_public_http_ips("https://example.com/") == ("93.184.216.34",)


def test_pre_auth_body_size_limit_chunked_and_deep_json_nesting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body_called = False
    orig_body = Request.body

    async def spy_body(self: Request) -> bytes:
        nonlocal body_called
        body_called = True
        return await orig_body(self)

    monkeypatch.setattr(Request, "body", spy_body)

    settings = GatewaySettings(api_keys=("kl-test-secret-key",), db_path=tmp_path / "limits.db")
    app = create_app(settings)
    try:
        big_len = str(1_048_577).encode("ascii")
        st_cl, _ = asyncio.run(
            _send_raw_asgi_request(
                app,
                "POST",
                "/v1/rag/documents",
                [(b"content-type", b"application/json"), (b"content-length", big_len)],
                [b"{}"],
            )
        )
        assert st_cl == 413
        assert body_called is False

        st_chunked, _ = asyncio.run(
            _send_raw_asgi_request(
                app,
                "POST",
                "/v1/rag/documents",
                [(b"content-type", b"application/json")],
                [b"a" * 600_000, b"b" * 600_000],
            )
        )
        assert st_chunked == 413

        for bad_headers in (
            [(b"content-length", b"abc")],
            [(b"content-length", b"-5")],
            [(b"content-length", b"10"), (b"content-length", b"20")],
        ):
            st_bad, _ = asyncio.run(_send_raw_asgi_request(app, "POST", "/v1/rag/documents", bad_headers, [b"{}"]))
            assert st_bad == 400
    finally:
        app.state.store.close()

    with _build_client(tmp_path / "nested") as client:
        deep = '{"a":' * 5000 + "1" + "}" * 5000
        resp = client.post(
            "/v1/rag/documents",
            headers={"Content-Type": "application/json", "X-API-Key": "kl-test-secret-key"},
            content=deep,
        )
        assert resp.status_code in (400, 422)


def test_gateway_store_releases_connections_from_dead_worker_threads(tmp_path: Path) -> None:
    store = GatewayStore(tmp_path / "churn.db")
    try:
        initial_count = len(store._conns)
        assert initial_count == 1
        worker_conns: list[sqlite3.Connection] = []
        worker_errors: list[BaseException] = []
        conns_guard = threading.Lock()

        def short_lived_worker(idx: int) -> None:
            try:
                assert store.record_webhook_once("web", f"churn-{idx}", f"sender-{idx}", "NEEDS_BUDGET") is True
                conn = store._conn()
                with conns_guard:
                    worker_conns.append(conn)
            except BaseException as exc:  # pragma: no cover
                worker_errors.append(exc)

        threads = [threading.Thread(target=short_lived_worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        threads.clear()
        assert worker_errors == []
        assert len(worker_conns) == 12

        gc.collect()
        gc.collect()

        assert len(store._conns) == initial_count
        for conn in worker_conns:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

        # Main thread connection remains healthy after worker cleanup
        assert store.journal_mode() == "wal"
    finally:
        store.close()
    assert len(store._conns) == 0


def test_gateway_store_cross_thread_close_drains_active_ops_disk_and_memory(tmp_path: Path) -> None:
    # 1. :memory: shutdown race — close() must wait for active _connect() borrow and never raise AssertionError
    mem_store = GatewayStore(":memory:")
    mem_entered = threading.Event()
    mem_release = threading.Event()
    mem_worker_errors: list[BaseException] = []
    mem_row_count: list[int] = []

    def mem_worker() -> None:
        try:
            with mem_store._connect() as conn:
                conn.execute(
                    "INSERT INTO api_audit_log (request_id, method, path, status_code, latency_ms, created_at) "
                    "VALUES ('r1', 'GET', '/v1/test', 200, 1.0, '2026-01-01T00:00:00Z')"
                )
                mem_entered.set()
                assert mem_release.wait(timeout=5.0)
                cnt = conn.execute("SELECT COUNT(*) FROM api_audit_log").fetchone()[0]
                mem_row_count.append(cnt)
        except BaseException as exc:  # pragma: no cover
            mem_worker_errors.append(exc)

    t_mem = threading.Thread(target=mem_worker)
    t_mem.start()
    assert mem_entered.wait(timeout=5.0)

    t_mem_close = threading.Thread(target=mem_store.close)
    t_mem_close.start()
    time.sleep(0.05)
    assert t_mem_close.is_alive(), "close() must block until active :memory: transaction finishes"

    mem_release.set()
    t_mem.join(timeout=5.0)
    t_mem_close.join(timeout=5.0)
    assert not t_mem.is_alive() and not t_mem_close.is_alive()
    assert mem_worker_errors == []
    assert mem_row_count == [1]
    with pytest.raises(sqlite3.ProgrammingError):
        mem_store._conn()
    with pytest.raises(sqlite3.ProgrammingError):
        mem_store.recent_audit()

    # 2. Disk WAL shutdown race — close() must wait for active disk borrows and reject new callers immediately
    disk_store = GatewayStore(tmp_path / "drain.db")
    disk_entered = threading.Event()
    disk_release = threading.Event()
    disk_worker_errors: list[BaseException] = []
    disk_row_count: list[int] = []

    def disk_worker() -> None:
        try:
            with disk_store._connect() as conn:
                conn.execute(
                    "INSERT INTO api_audit_log (request_id, method, path, status_code, latency_ms, created_at) "
                    "VALUES ('d1', 'GET', '/v1/drain', 200, 1.0, '2026-01-01T00:00:00Z')"
                )
                disk_entered.set()
                assert disk_release.wait(timeout=5.0)
                cnt = conn.execute("SELECT COUNT(*) FROM api_audit_log").fetchone()[0]
                disk_row_count.append(cnt)
        except BaseException as exc:  # pragma: no cover
            disk_worker_errors.append(exc)

    t_disk = threading.Thread(target=disk_worker)
    t_disk.start()
    assert disk_entered.wait(timeout=5.0)

    t_disk_close = threading.Thread(target=disk_store.close)
    t_disk_close.start()
    time.sleep(0.05)
    assert t_disk_close.is_alive(), "close() must wait until active disk borrow finishes"
    with pytest.raises(sqlite3.ProgrammingError):
        disk_store.recent_audit()

    disk_release.set()
    t_disk.join(timeout=5.0)
    t_disk_close.join(timeout=5.0)
    assert not t_disk.is_alive() and not t_disk_close.is_alive()
    assert disk_worker_errors == []
    assert disk_row_count == [1]
    assert len(disk_store._conns) == 0


def test_audit_middleware_skips_health_and_truncates_long_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _build_client(tmp_path) as client:
        store = client.app.state.store  # type: ignore[attr-defined]
        for _ in range(3):
            r = client.get("/health")
            assert r.status_code == 200
            assert "X-Request-ID" in r.headers

        assert store.recent_audit(limit=20) == []

        long_path = "/v1/unknown/" + "x" * 400
        r_long = client.get(long_path)
        assert r_long.status_code == 404

        items = store.recent_audit(limit=20)
        assert len(items) == 1
        assert items[0]["path"] == long_path[:256]
        assert len(str(items[0]["path"])) == 256
        assert all(item["path"] != "/health" for item in items)

        # Audit DB error on an audited route must still not crash the HTTP response
        monkeypatch.setattr(
            store,
            "log_request",
            lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
        )
        r_err = client.get("/v1/audit/recent", headers={"X-API-Key": "kl-test-secret-key"})
        assert r_err.status_code == 200
        assert "X-Request-ID" in r_err.headers


def test_gdpr_optout_word_boundaries_and_budget_edge_cases(tmp_path: Path) -> None:
    # Budget parser unit regressions
    for neg in (
        "-500 EUR",
        "-500€",
        "-$500",
        "-€500",
        "$-500",
        "€-500",
        "-15 500 EUR",
        "-1.250k EUR",
        "\u2212500 EUR",
    ):
        assert _extract_budget_eur(neg) is None, f"Negative amount should be rejected: {neg!r}"

    assert _extract_budget_eur("Descuento -500 EUR, presupuesto neto 1 500 EUR") == 1500.0
    assert _extract_budget_eur("Proyecto bot - 500 EUR") == 500.0
    assert _extract_budget_eur("15 500 EUR") == 15500.0
    assert _extract_budget_eur("15 500€") == 15500.0
    assert _extract_budget_eur("€15 500") == 15500.0
    assert _extract_budget_eur("$15 500") == 15500.0
    assert _extract_budget_eur("15 500,50 EUR") == 15500.5
    assert _extract_budget_eur("15\u00a0500 EUR") == 15500.0
    assert _extract_budget_eur("1 000 000 EUR") is None
    assert _extract_budget_eur("1.250k EUR") == 1250.0
    assert _extract_budget_eur("$1.250k") == 1250.0
    assert _extract_budget_eur("€1,250k") == 1250.0
    assert _extract_budget_eur("€2.500k") == 2500.0
    assert _extract_budget_eur("1.250 EUR") == 1250.0

    # End-to-end webhook regressions for GDPR/RGPD word boundaries & budget parsing
    with _build_client(tmp_path) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        cases = [
            ("Queremos bajar costes con RGPD", "NEEDS_BUDGET", None),
            ("Queremos bajar costes con RGPD presupuesto 15 500 EUR", "HANDOFF_READY", 15500.0),
            ("GDPR compliant icon generator", "NEEDS_BUDGET", None),
            ("GDPR compliant icon generator budget 1.250k EUR", "HANDOFF_READY", 1250.0),
            ("Necesitamos rebajas automatizadas RGPD", "NEEDS_BUDGET", None),
            ("Descuento -500 EUR sin confirmar", "NEEDS_BUDGET", None),
            ("Solicito baja RGPD", "COMPLAINT_OPTOUT", None),
            ("Report you to ICO GDPR", "COMPLAINT_OPTOUT", None),
            ("GDPR opt-out", "COMPLAINT_OPTOUT", None),
            ("RGPD erasure", "COMPLAINT_OPTOUT", None),
            ("Denuncia AEPD RGPD", "COMPLAINT_OPTOUT", None),
        ]
        for idx, (text, exp_status, exp_budget) in enumerate(cases):
            resp = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "web", "message_id": f"shield-v3-{idx}", "sender_id": "s1", "text": text},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == exp_status, f"Unexpected status for {text!r}: {body}"
            assert body["estimated_budget_eur"] == exp_budget, f"Unexpected budget for {text!r}: {body}"


def test_gateway_store_commit_failure_rolls_back_without_poisoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Real C-level SQLite COMMIT failure via DEFERRABLE INITIALLY DEFERRED FK (disk WAL + :memory:)
    for label, target in (("disk", tmp_path / "commit_fail.db"), ("memory", Path(":memory:"))):
        with GatewayStore(target) as store:
            with store._connect() as conn:
                conn.execute("CREATE TABLE fk_parent (id INTEGER PRIMARY KEY)")
                conn.execute(
                    "CREATE TABLE fk_child ("
                    "id INTEGER PRIMARY KEY, "
                    "parent_id INTEGER REFERENCES fk_parent(id) DEFERRABLE INITIALLY DEFERRED"
                    ")"
                )

            with pytest.raises(sqlite3.IntegrityError):
                with store._connect() as conn:
                    conn.execute("INSERT INTO fk_child (id, parent_id) VALUES (1, 999)")

            # Persistent connection must NOT be poisoned with an open transaction
            assert store._conn().in_transaction is False, f"{label} store left connection in_transaction after COMMIT error"

            # Subsequent BEGIN IMMEDIATE and writes on same thread must succeed
            assert store.upsert_rag_chunks("AFTER-FAIL", [("AFTER-FAIL::c001", "T", "S", "ok body", "0" * 16)]) == 1
            assert store.record_webhook_once("web", f"after-{label}", "s1", "NEEDS_BUDGET") is True

            # On disk WAL, another thread must NOT be blocked by a leaked WAL writer lock
            if label == "disk":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    other_ok = pool.submit(
                        store.record_webhook_once, "web", "other-thread-after-fail", "s2", "NEEDS_BUDGET"
                    ).result(timeout=5.0)
                assert other_ok is True

    # 2. Fault-injected OperationalError during COMMIT (disk WAL + :memory:)
    real_connect = sqlite3.connect
    for label, target in (("disk_op", tmp_path / "commit_op_fail.db"), ("mem_op", Path(":memory:"))):
        fail_next_commit = {"armed": False}
        rollback_calls = {"count": 0}

        class _CommitFaultConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner

            def commit(self) -> None:
                if fail_next_commit["armed"]:
                    fail_next_commit["armed"] = False
                    raise sqlite3.OperationalError("database is locked")
                self._inner.commit()

            def rollback(self) -> None:
                rollback_calls["count"] += 1
                self._inner.rollback()

            def __enter__(self) -> _CommitFaultConn:
                self._inner.__enter__()
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> bool | None:
                if exc_type is None:
                    self.commit()
                else:
                    self.rollback()
                return None

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        monkeypatch.setattr(
            sqlite3,
            "connect",
            lambda *a, **kw: _CommitFaultConn(real_connect(*a, **kw)),  # type: ignore[arg-type]
        )
        with GatewayStore(target) as store:
            fail_next_commit["armed"] = True
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                store.record_webhook_once("whatsapp", f"op-{label}", "s1", "HANDOFF_READY")
            assert rollback_calls["count"] >= 1, f"{label}: rollback() was not invoked after failed COMMIT"
            assert store._conn().in_transaction is False
            assert store.upsert_rag_chunks("RECOVERED", [("RECOVERED::c001", "T", "S", "recovered", "1" * 16)]) == 1
            assert store.record_webhook_once("whatsapp", f"op-{label}", "s1", "HANDOFF_READY") is True
            if label == "disk_op":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    other_ok = pool.submit(
                        store.record_webhook_once, "whatsapp", "op-other-thread", "s2", "HANDOFF_READY"
                    ).result(timeout=5.0)
                assert other_ok is True


def test_control_chars_invisible_fillers_multiline_optout_and_redos_timing(tmp_path: Path) -> None:
    # 1. Reject Mn/Me-only, Cc-only, and Hangul/Braille filler-only payloads in _clean_non_empty
    invisible_ids = (
        "\ufe0f\ufe0f",
        " \ufe0f \ufe0f ",
        "\u0301\u0301",
        "\u0489\u0489",
        "a\ufe0f",
        "\x01\x02",
        "\x07\x08",
        "\x0b\x0c",
        "\x1f\x7f",
        "\x80\x9f",
        "\u115f\u1160",
        "\u3164\u3164",
        "\uffa0\uffa0",
        "\u2800\u2800",
        "\u180b\u180c",
        "\U000e0100\U000e0101",
    )
    for bad in invisible_ids:
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id=bad, sender_id="ok-sender", text="hello")
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id="ok-msg", sender_id=bad, text="hello")
        with pytest.raises(ValidationError):
            RagQueryRequest(query=bad)
    for bad_text in ("\ufe0f\ufe0f", "\x01\x02", "\u3164", "\u2800", "\u115f", "\uffa0", "\u180b"):
        with pytest.raises(ValidationError):
            LeadWebhookRequest(channel="whatsapp", message_id="ok-msg", sender_id="ok-sender", text=bad_text)

    # 2. Direct normalization / folding / classification strip Cc + fillers
    assert _normalize_lead_text("unsub\x01\x07\x0b\x0c\x1f\x7fscribe") == "unsubscribe"
    assert _normalize_lead_text("unsub\x80\x85\x9f\u115f\u1160\u3164\uffa0\u2800\u180b\U000e0100scribe") == "unsubscribe"
    assert _fold_unicode("borra\x01\x85\u115f\u1160\u3164\uffa0\u2800\u180b\U000e0100") == "borra"
    assert classify_lead_service("scrap\x01ing de precios") == "web_scraping"
    assert classify_lead_service("work\u3164flow automatizado") == "b2b_automation"

    # 3. Webhook end-to-end: Cc, fillers, and multi-line GDPR/RGPD opt-outs + benign multi-line check
    cases = [
        ("unsub\x01scribe me 500 EUR", "COMPLAINT_OPTOUT", None),
        ("delete\x07 my data 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\x0bscribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\x7fscribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\x85scribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\x9fscribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\u115fscribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\u1160scribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\u3164scribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\uffa0scribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\u2800scribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("unsub\u180bscribe 500 EUR", "COMPLAINT_OPTOUT", None),
        ("crypto\x02 airdrop", "SPAM_BLOCKED", None),
        ("crypto\u3164 airdrop", "SPAM_BLOCKED", None),
        ("crypto\u2800 airdrop", "SPAM_BLOCKED", None),
        ("GDPR\nerasure 500 EUR", "COMPLAINT_OPTOUT", None),
        ("RGPD:\nSolicito baja", "COMPLAINT_OPTOUT", None),
        ("GDPR\r\nopt-out 1500 EUR", "COMPLAINT_OPTOUT", None),
        ("Solicito baja\npor RGPD presupuesto 900 EUR", "COMPLAINT_OPTOUT", None),
        ("Are you GDPR\ncompliant? Budget 1500 EUR", "HANDOFF_READY", 1500.0),
    ]
    with _build_client(tmp_path, rpm=200) as client:
        headers = {"X-API-Key": "kl-test-secret-key"}
        for idx, (text, exp_status, exp_budget) in enumerate(cases):
            resp = client.post(
                "/v1/leads/webhook",
                headers=headers,
                json={"channel": "whatsapp", "message_id": f"cc-ml-{idx}", "sender_id": "s1", "text": text},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == exp_status, f"Unexpected status for {text!r}: {body}"
            assert body["estimated_budget_eur"] == exp_budget

    # 4. ReDoS timing guard (<0.15s) for _GDPR_OPTOUT_RE (re.DOTALL) and normalization on 2000-char adversarial text
    adversarial_inputs = (
        ("gdpr\n" + "x " * 14) * 55,
        ("borra" + "a" * 30 + "\n") * 50,
        ("delete all " + "z" * 20 + "\n") * 50,
        ("rgpd:\n" + "\x01\u3164\u2800" * 10 + "info ") * 40,
    )
    t0 = time.perf_counter()
    for payload in adversarial_inputs:
        norm = _normalize_lead_text(payload[:2000])
        _GDPR_OPTOUT_RE.search(norm)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.15, f"Regex / normalization took too long: {elapsed:.4f}s"


def test_rag_fts_bm25_weights_prioritize_section_ref_over_title() -> None:
    with GatewayStore(":memory:") as store:
        store.upsert_rag_chunks(
            "DOC-TITLE",
            [("DOC-TITLE::c001", "zephyrium alpha", "beta gamma", "delta epsilon zeta eta", "a" * 16)],
        )
        store.upsert_rag_chunks(
            "DOC-SEC",
            [("DOC-SEC::c001", "beta gamma", "zephyrium alpha", "delta epsilon zeta eta", "b" * 16)],
        )
        rows = store.search_rag_fts('"zephyrium"', top_k=2)
        assert len(rows) == 2
        assert rows[0]["doc_id"] == "DOC-SEC"
        assert float(rows[0]["raw_bm25"]) < float(rows[1]["raw_bm25"])



