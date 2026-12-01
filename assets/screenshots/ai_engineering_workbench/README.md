# AI Engineering Workbench Screenshots

This directory contains **5 verified live-browser screenshots** (`1440×900`) captured from the locally running **Ola AI Engineering Workbench** (`app/streamlit_v2_workbench.py`) connected to the live FastAPI + SSE backend (`api/main.py`, `http://127.0.0.1:8000`).

All screenshots were captured in default safe mode (`deterministic_mock`, `external_api_called=False`) with zero credentials, zero local absolute paths, and zero internal sprint version labels exposed in the UI.

## Screenshot Index

| # | File | Capability Shown |
|---|---|---|
| 1 | `01_retrieval_ablation_overview.png` | Workbench hero (`FastAPI + SSE Connected`), 4 retrieval KPI cards (`P@3 0.8611 -> 1.0000`, `NDCG@5 0.9086 -> 1.0000`, `Top-1 Polarity Flip 16.7% -> 0.0%`, `CPU P50 210.1 ms`), and 36-query 4-strategy ablation table |
| 2 | `02_retrieval_live_playground.png` | Live retrieval playground via `POST /api/v1/retrieve` (`hybrid_rerank_filter`, warm latency `123.87 ms`) returning 4 positive reviews (`★4–★5`) with Cross-Encoder rerank, RRF, Dense, and BM25 score pills |
| 3 | `03_langgraph_multi_step_agent.png` | LangGraph Stateful Multi-Step AI Analyst via `POST /api/v1/chat/stream` (SSE) executing 3 tools in one turn with real-time node stream timings, `Guard Passed: True`, structured synthesis, and `Tool Calls Trace` |
| 4 | `04_e2e_eval_and_trace_inspector.png` | 30-scenario 6-category E2E evaluation breakdown (`1.0000` pass rate, multi-step/multi-turn/self-correction/refusal KPIs) and live `Structured JSONL Trace Inspector` |
| 5 | `05_api_service_and_docker.png` | Live FastAPI `/health` payload (`version: 2.0.0`), 7-endpoint REST & SSE service contract table, and one-command `docker compose up --build` deployment stack |
