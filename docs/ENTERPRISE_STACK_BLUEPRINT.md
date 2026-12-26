# Enterprise Heavy Dashboard Architecture & Ready-to-Use Prompt

> **Note:** The active **EyeText AI / Face & Corneal Vision Studio** web app (`web/`) intentionally runs **100% locally in the browser** with Apache ECharts 5 + Canvas fallbacks to honor zero-retention privacy requirements and instant zero-build deployment on Starter Tier Cloud Run. Use this blueprint when building a separate multi-user SaaS / enterprise analytics deployment.

## Recommended Stack Mapping

| Layer | Technology | Role in EyeText Enterprise |
| --- | --- | --- |
| **Frontend Framework** | Next.js (App Router, React + TypeScript) | SSR/RSC shell, strict typing, modular dashboard routes |
| **UI & Styling** | Tailwind CSS + Shadcn UI | Accessible Radix primitives, dark/light tokens, responsive grid |
| **State Management** | Zustand | Lightweight store for gaze mode, calibration state, active HUD theme |
| **Heavy Charts** | Apache ECharts 5 / Plotly.js (Canvas/WebGL) | Real-time 60fps telemetry, gaze heatmaps, 3D corneal rays, SNR curves |
| **Large Data Tables** | TanStack Table + TanStack Virtual | Virtualized 100k+ frame/OCR benchmark logs with sort/filter/pin |
| **Server State & Cache** | TanStack Query | Deduplicated fetching, optimistic updates, polling/invalidation |
| **Real-Time Streaming** | WebSockets / SSE | Live metric stream, worker job progress, calibration telemetry |
| **Backend API** | FastAPI (Python 3.12) | OpenCV / OCR / benchmark endpoints, Pydantic schemas, async IO |
| **In-Memory Caching** | Redis | Hot session telemetry, rate limits, pub/sub fanout, Celery broker |
| **Database & Analytics** | PostgreSQL + TimescaleDB (or ClickHouse) | Relational metadata + hypertable time-series gaze/OCR metrics |
| **Auth & RBAC** | Clerk or Auth.js | OAuth/SSO, org roles (`viewer`, `researcher`, `admin`), audit trails |
| **Background Tasks** | Celery (Python) | Heavy async batch benchmarks, dataset generation, video exports |

## Ready-to-Use System Prompt (Copy & Paste)

```text
Act as a Principal Full-Stack Architect and Computer Vision Engineer. Build an enterprise-grade, privacy-first "Face & Corneal Vision Analytics Platform" using:
- Frontend: Next.js (App Router, React, TypeScript), Tailwind CSS, Shadcn UI, Zustand, TanStack Query, TanStack Table + TanStack Virtual, Apache ECharts 5 (Canvas/WebGL).
- Backend: FastAPI (Python 3.12), WebSockets/SSE for live telemetry & job progress, Celery workers for async batch OCR/benchmark suites.
- Data & Infra: Redis (caching + broker), PostgreSQL + TimescaleDB (time-series metrics), Clerk or Auth.js (RBAC: viewer/researcher/admin), Docker Compose for local dev.

Core Requirements:
1. Keep raw webcam frames and eye crops processed locally on-device by default — never store biometric video or infer private screen content from others' eye reflections without explicit opt-in consent.
2. Provide a Live Tracker, consent-based Eye Control Assistant (hybrid iris+head fusion, 5/9-point Z-score standardized calibration, blink freeze, Space/Esc safety shortcuts, live camera preview & gaze error heatmap), Corneal Lab (radial unwarp, glint inpainting, adaptive CLAHE, SNR scaling curve, luminance histogram), Benchmark Explorer (Apache ECharts bar/scatter + virtualized TanStack Table with search/filter/sort), Tutorial, and Notebook.
3. Label every synthetic benchmark run clearly as SYNTHETIC_SIMULATION (never claim 100% real-world accuracy without independent real-world validation).
4. Include unit/integration tests (pytest + Vitest/Playwright), OpenAPI schemas, CI workflow, environment validation (no secrets committed), and rollback documentation.
```
