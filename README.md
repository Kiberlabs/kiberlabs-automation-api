# KiberLabs — Production B2B Automation API Gateway (FastAPI + Docker)

[![CI](https://github.com/Kiberlabs/kiberlabs-automation-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiberlabs/kiberlabs-automation-api/actions/workflows/ci.yml)

![KiberLabs B2B Automation API Gateway](assets/cover_05_automation_api.jpg)

A production-ready **FastAPI + Docker B2B automation gateway** uniting KiberLabs' deterministic Python engines behind **constant-time API-Key authentication**, **sliding-window rate limiting**, **SSRF validation**, **atomic webhook idempotency**, and **concurrent SQLite (`WAL` + `FTS5`)** persistence.

Built as a reusable deployment accelerator so B2B teams can go from specification to a hardened, containerized REST service with live OpenAPI/Swagger (`/docs`) in days instead of weeks.


> **Public Evaluation Sandbox & Scope Note:** This repository contains the open reference core and deterministic `pytest` harness operating on inline synthetic payloads in `tests/test_api.py` with isolated `tmp_path` / `:memory:` SQLite stores under the [MIT License](LICENSE). Production connectors (live anti-bot scrapers, WhatsApp/Telegram cloud webhooks, ERP/SAP & VIES adapters, and multi-tenant deployment manifests) are maintained in **KiberLabs Private Enterprise Repositories** and delivered under client SOW.
---

## Architecture

```mermaid
flowchart LR
    Client["B2B Client / Webhook"] --> MW["Audit Middleware\n(X-Request-ID · 1 MB Cap · Latency)"]
    MW --> Sec["Security Gate\n(Constant-Time Static X-API-Key · hmac.compare_digest · Rate Limiter)"]
    Sec --> R1["POST /v1/sieve/evaluate\n(SSRF + Net-Margin Sieve)"]
    Sec --> R2["POST /v1/leads/webhook\n(Atomic Idempotent Lead Triage)"]
    Sec --> R3["POST /v1/rag/{documents,query}\n(FTS5 BM25 Grounded Citations)"]
    R1 & R2 & R3 & MW <--> DB[("SQLite WAL + FTS5\nAudit · Webhooks · Citations")]
```

## Key Engineering Highlights

- **Constant-Time Static X-API-Key (`hmac.compare_digest`) & Rate Limiting:** Protects all `/v1/*` routes via constant-time comparison of SHA-256 digests against static `X-API-Key` credentials (`hmac.compare_digest`, not cryptographic HMAC request signing), paired with a per-key sliding-window rate limiter (`429 Too Many Requests` + `Retry-After` + `X-RateLimit-Remaining`) and a per-IP failed-authentication limiter (`auth_fail_limiter`, keyed on `request.client.host` / `"unknown"`). Both limiters are **single-worker, in-process memory only** — running multiple Uvicorn workers or replicas multiplies effective quotas and resets counters on restart (use a shared Redis store for multi-worker/HA deployments and configure trusted proxy headers when running behind ingress/NAT).
- **1 MB Streaming Request Body Cap & Audit Hygiene:** Pure zero-buffering ASGI middleware enforces a `1 MB` (`1,048,576` bytes) request body cap before and during streaming (`413 Payload Too Large` on oversized `Content-Length` or chunked payloads; `400 Bad Request` on invalid, negative, or conflicting `Content-Length` headers), attaches `X-Request-ID`, truncates audited paths to `256` characters, and skips SQLite audit writes for `/health` liveness probes.
- **Multi-Stage Non-Root Docker Build:** Slim Python 3.11 container running as unprivileged `appuser` with built-in HTTP `/health` liveness check and persistent `/app/data` SQLite WAL storage when mounted with `-v`.
- **SQLite WAL + FTS5 Core:** Zero external database setup needed for SMEs; enforces `PRAGMA journal_mode=WAL`, `busy_timeout=5000`, automatic dead-thread connection cleanup, atomic `(channel, message_id)` deduplication, and accent-insensitive BM25 search.
- **Full Automated Integration Suite:** Verified end-to-end with FastAPI `TestClient` + `pytest` across auth (`401`), rate limiting (`429`), body limits (`413`/`400`), SSRF (`422`), webhook retries, and RAG zero-hallucination abstention.

---

## Quickstart

```bash
# 1. Install dependencies & run automated integration tests
pip install -e ".[dev]"
pytest -v

# 2. Run locally with Uvicorn (single worker; Swagger UI at http://127.0.0.1:8000/docs)
KIBERLABS_API_KEYS=kl-dev-demo-key uvicorn kiberlabs_api.app:app --reload

# 3. Or build & run in Docker (mount /app/data so SQLite WAL state persists across container recreates)
docker build -t kiberlabs-automation-api .
docker run -p 8000:8000 -v kiberlabs_data:/app/data -e KIBERLABS_API_KEYS=your-secret-key kiberlabs-automation-api
```

---

## API Endpoints

| Method & Path | Auth | Description |
| :--- | :--- | :--- |
| `GET /health` | Public | Liveness probe & active SQLite WAL check (excluded from DB audit writes) |
| `POST /v1/sieve/evaluate` | `X-API-Key` | Batch SKU net-margin sieve with SSRF URL boundary guard |
| `POST /v1/leads/webhook` | `X-API-Key` | Idempotent WhatsApp/Telegram/Web lead qualification webhook |
| `POST /v1/rag/documents` | `X-API-Key` | Article/section-aware document indexing into SQLite FTS5 |
| `POST /v1/rag/query` | `X-API-Key` | BM25 grounded citation retrieval with `INSUFFICIENT_EVIDENCE` gate |
| `GET /v1/audit/recent` | `X-API-Key` | Recent HTTP request telemetry (`request_id`, status, latency) |

---

## License

[MIT](LICENSE) — Built by **KiberLabs Engineering** (*AI & Python Automation Studio*).
