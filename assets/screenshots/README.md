# Screenshots Gallery

This directory contains **23 verified live-browser screenshots** covering both complementary frontends of the **Ola Customer Experience AI Analysis Platform**.

## 1. AI Engineering Workbench (`app/streamlit_v2_workbench.py` + FastAPI SSE — 5 Screenshots)

Captured at `1440×900` connected live to `api/main.py` (`http://127.0.0.1:8000`) in default safe mode (`deterministic_mock`, `external_api_called=False`). See [`ai_engineering_workbench/README.md`](ai_engineering_workbench/README.md).

| # | Image | Highlighted Capability |
|---:|---|---|
| 1 | `ai_engineering_workbench/01_retrieval_ablation_overview.png` | Hero status bar (`FastAPI + SSE Connected`), 4 retrieval KPI cards, and 36-query 4-strategy ablation table |
| 2 | `ai_engineering_workbench/02_retrieval_live_playground.png` | Live `POST /api/v1/retrieve` playground (`hybrid_rerank_filter`, warm latency `123.87 ms`, Rerank/RRF/Dense/BM25 score badges) |
| 3 | `ai_engineering_workbench/03_langgraph_multi_step_agent.png` | Live `POST /api/v1/chat/stream` SSE multi-step LangGraph Agent (3 tools in one turn, node timings, `Guard Passed: True`, `Tool Calls Trace`) |
| 4 | `ai_engineering_workbench/04_e2e_eval_and_trace_inspector.png` | 30-scenario 6-category E2E evaluation breakdown (`1.0000` pass rate) and live `Structured JSONL Trace Inspector` |
| 5 | `ai_engineering_workbench/05_api_service_and_docker.png` | Live `/health` payload (`version: 2.0.0`), 7-endpoint REST/SSE service contract, and Docker Compose deployment guide |

## 2. Classic Analytics Dashboard (`app/streamlit_app.py` — 18 Screenshots)

Captured from the visually frozen 7-tab Analytics Dashboard under [`phase_7_7_1_final_dashboard/`](phase_7_7_1_final_dashboard/).

| # | Image | Highlighted Capability |
|---:|---|---|
| 1 | `phase_7_7_1_final_dashboard/01_project_overview.png` | Project Overview, dataset KPIs, sentiment distribution & capability boundaries |
| 2 | `phase_7_7_1_final_dashboard/03_model_performance.png` | 3-class vs. binary Macro F1 comparison & neutral bottleneck analysis |
| 3 | `phase_7_7_1_final_dashboard/05_retrieval_evaluation_overview.png` | Weakly supervised Chroma retrieval evaluation (`Precision@3/5`, `Hit@5`, `MRR`) |
| 4 | `phase_7_7_1_final_dashboard/07_rag_summary_demo.png` | Grounded RAG Summary workbench (default safe mock mode, explicit API confirmation gate) |
| 5 | `phase_7_7_1_final_dashboard/09_ai_analyst_overview.png` | Deterministic Tool Router + lightweight single-turn AI Analyst Orchestrator (`is_full_agent=False`) |
| 6 | `phase_7_7_1_final_dashboard/12_quality_and_safety_overview.png` | Rule-based Summary Quality Guard & 3-query real API smoke validation summary |

See [`phase_7_7_1_final_dashboard/README.md`](phase_7_7_1_final_dashboard/README.md) for the full 18-image index.
