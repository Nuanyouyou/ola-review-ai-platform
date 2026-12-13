<div align="center">

# 🚕 Ola Customer Experience AI Analysis Platform

[简体中文](README.md) | **English**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)](#architecture)
[![Hybrid RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20RRF%20%2B%20Rerank-7C3AED)](#key-features)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)](#api-overview)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](#docker-compose)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

An **Agentic RAG and NLP customer experience analysis platform** built on **3,578 real ride-hailing reviews**. Combines multi-paradigm sentiment modeling, negative complaint topic clustering, hybrid retrieval with reranking, a stateful multi-step LangGraph agent, and a FastAPI (SSE) + Streamlit workbench for evidence-grounded product insights.

</div>

> **Privacy & Runtime Note**: To protect third-party review privacy and keep the repository lightweight, raw review CSVs, model weights, and local Chroma binaries are excluded. The platform runs offline out of the box (`allow_external_api = False`) for unit tests and UI exploration.

---

## ✨ Key Features

- 🧠 **Multi-Paradigm Sentiment Modeling & Complaint Clustering**: Compares TF-IDF baselines, Sentence-BERT embeddings + linear classification, and DistilBERT fine-tuning (custom PyTorch loop) under leakage-free splits, paired with a binary ablation on ambiguous 3-star reviews and KMeans clustering over negative complaints.
- 🔍 **BM25 + RRF Hybrid Retrieval & Cross-Encoder Reranking**: Resolves polarity-inversion errors and exact keyword misses in dense-only retrieval via `Okapi BM25 + Dense RRF + Cross-Encoder reranking + conservative sentiment filtering`, cutting Top-1 polarity flips from **16.7%** to **0%** and raising `P@3` from **0.86** to **1.00** on the 36-query ablation.
- 🤖 **Stateful Multi-Step Self-Correcting LangGraph Agent**: Supports single-turn multi-tool comparative analysis and `MemorySaver` multi-turn context; a grounding guard catches fabricated review IDs or unsupported claims and triggers automatic revision (up to 2 rounds).
- 📊 **End-to-End Evaluation & Tracing**: Includes a 30-scenario bilingual benchmark (single-aspect RAG, multi-tool comparison, multi-turn memory, fault-injected self-correction, and out-of-scope refusal) plus thread-safe redacted JSONL tracing.
- 🚀 **Decoupled Serving & Dual Workbenches**: Delivers a FastAPI service with real per-node SSE streaming, an AI Engineering Workbench, a preserved Classic Analytics Dashboard, and Docker Compose.

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph Access["1. Dual Workbenches & API Layer"]
        direction LR
        WB2["🖥️ AI Engineering Workbench (:8602)<br/>Retrieval Playground · Agent · Eval"] --> API["⚡ FastAPI Service<br/>REST + Real SSE · :8000"]
        WB1["📊 Classic Dashboard (:8601)<br/>Analytics · Models · Topics"] --> API
    end

    subgraph Agent["2. LangGraph Stateful Multi-Step Agent"]
        direction TB
        PLAN["1. Plan & Select Tools (Multi-Tool Comparison / Multi-Turn)"]
        PLAN --> EXEC["2. Execute Retrieval & Analytics Tools"]
        EXEC --> GEN["3. Synthesize Grounded Answer with Review Citations"]
        GEN --> GUARD{"4. Citation & Faithfulness Guard"}
        GUARD -- "Invalid Citation / Hallucination (≤2)" --> REV["🔧 Auto-Revision Loop"]
        REV --> GUARD
        GUARD -- "Passed" --> OUT["✅ Final Response + MemorySaver Context"]
    end

    subgraph Base["3. Hybrid Retrieval, NLP & Telemetry"]
        direction LR
        RET[("🔍 Hybrid Retrieval & Reranking<br/>BM25 + Chroma Dense RRF<br/>Cross-Encoder + Sentiment Filter")]
        NLP[("🧠 Offline NLP Foundation<br/>Sentiment (TF-IDF / MiniLM / DistilBERT)<br/>Negative Topic KMeans")]
        TRACE[("📜 Redacted JSONL Traces<br/>Latency & Tool Audit Log")]
    end

    API --> PLAN
    EXEC -. "Hybrid Search" .-> RET
    EXEC -. "Metrics & Topics" .-> NLP
    OUT -. "Log Trace" .-> TRACE

    classDef client fill:#EFF6FF,stroke:#3B82F6,color:#1E3A8A
    classDef service fill:#ECFDF5,stroke:#10B981,color:#065F46
    classDef agent fill:#FFF7ED,stroke:#F97316,color:#7C2D12
    classDef guard fill:#FEF2F2,stroke:#EF4444,color:#991B1B
    classDef ok fill:#F0FDF4,stroke:#16A34A,color:#14532D
    classDef base fill:#F5F3FF,stroke:#8B5CF6,color:#4C1D95

    class WB2,WB1 client
    class API service
    class PLAN,EXEC,GEN,REV agent
    class GUARD guard
    class OUT ok
    class RET,NLP,TRACE base
```

---

## 🖥️ Workbench Preview

### 1. Hybrid Retrieval Ablation Overview
![Retrieval Ablation Overview](assets/screenshots/ai_engineering_workbench/01_retrieval_ablation_overview.png)

> Compares all 4 retrieval strategies (dense baseline, BM25+Dense RRF, Cross-Encoder reranking, and conservative sentiment filtering) across ranking accuracy, polarity flip rate, and latency trade-offs.

### 2. Live Hybrid Retrieval Playground
![Retrieval Live Playground](assets/screenshots/ai_engineering_workbench/02_retrieval_live_playground.png)

> Run ad-hoc queries interactively across strategies to inspect stage-by-stage timing and retrieved user review evidence (with ratings, dates, and relevance scores) for rapid bad-case debugging.

### 3. LangGraph Multi-Step Agent & Live SSE Stream
![LangGraph Multi-Step Agent](assets/screenshots/ai_engineering_workbench/03_langgraph_multi_step_agent.png)

> Streams node transitions and multi-tool coordination over FastAPI SSE for compound analytical questions (e.g., comparing driver cancellations vs. refund complaints) with traceable review citations.

### 4. 30-Scenario E2E Evaluation & Trace Inspector
![E2E Evaluation and Trace Inspector](assets/screenshots/ai_engineering_workbench/04_e2e_eval_and_trace_inspector.png)

> Displays 6-category E2E benchmark pass rates, latency percentiles, and expandable JSONL traces detailing tool calls and grounding guard outcomes per request.

### 5. FastAPI Service Contract & Container Status
![API Service and Docker](assets/screenshots/ai_engineering_workbench/05_api_service_and_docker.png)

> Shows live backend health, endpoint contracts, vectorstore readiness, and Docker Compose deployment status with automatic offline fallback.

> Full 23-image screenshot gallery across both workbenches: [assets/screenshots/README.md](assets/screenshots/README.md).

---

## 📊 Evaluation Summary

Full modeling comparisons, retrieval ablations, human-graded relevance checks, and 30-scenario agent logs live in `reports/`. Key highlights:

| Area | Highlight | Detailed Report |
| --- | --- | --- |
| 🔍 Retrieval Ablation (36 Queries) | Full hybrid + rerank + filter pipeline cuts Top-1 polarity flips from **16.7%** to **0%** and lifts `P@3` from **0.86** to **1.00** | [Retrieval Ablation Report (ZH)](reports/retrieval_ablation_v2_report_zh.md) |
| 📝 Human Gold Qrels (Subset) | On 3 queries / 19 manually graded pairs, `NDCG@5` improves from **0.39** to **0.63** | [Human Qrels Report (ZH)](reports/retrieval_gold_eval_v2_report_zh.md) |
| 🧠 Sentiment Modeling | DistilBERT fine-tuning leads 3-class Macro F1 (**0.65**); binary control without ambiguous 3-star reviews reaches **0.92** | [DistilBERT Report (ZH)](reports/distilbert_finetuning_report_zh.md) · [Binary Control (ZH)](reports/binary_sentiment_report_zh.md) |
| 🤖 30-Scenario Agent E2E | All multi-step, multi-turn, fault-injection self-correction, and refusal cases pass (~**263 ms** offline median) | [Agent E2E Report (ZH)](reports/agent_e2e_eval_v2_report_zh.md) |
| ✅ Automated Tests | **219** clean-clone unit tests passing across 23 core modules | `python -m unittest` |

---

## 🚀 Quick Start

### Local Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Clean-Clone Unit Tests & Local Stack

```bash
# Run all 23 clean-clone test modules (no raw CSV or API key required)
python -m unittest \
  tests.test_agent_tools tests.test_ai_analyst_agent tests.test_ai_analyst_agent_evaluation \
  tests.test_ai_analyst_tab tests.test_binary_sentiment_experiment tests.test_data_preprocessing \
  tests.test_evaluate_models tests.test_evaluate_retrieval tests.test_finetune_distilbert \
  tests.test_llm_api_mode tests.test_llm_summarizer tests.test_rag_engine tests.test_rag_pipeline \
  tests.test_real_api_summary_examples tests.test_streamlit_app tests.test_tool_router \
  tests.test_tool_router_evaluation tests.test_topic_clustering tests.test_train_embedding_model \
  tests.test_hybrid_retriever_v2 tests.test_langgraph_analyst tests.test_agent_e2e_v2 \
  tests.test_api_and_workbench_v2 -v
```

Launch FastAPI and the Streamlit workbenches (or run `run_v2_stack.bat` on Windows):

```bash
# Terminal 1 — FastAPI (http://127.0.0.1:8000/docs)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — AI Engineering Workbench (http://127.0.0.1:8602)
streamlit run app/streamlit_v2_workbench.py --server.port 8602

# Optional — Classic Analytics Dashboard (http://127.0.0.1:8601)
streamlit run app/streamlit_app.py --server.port 8601
```

### Docker Compose

```bash
docker compose up --build
```

### Local Vectorstore Rebuild & Optional External LLM

If you have a legitimately obtained `OlaCustomerReviews.csv` in `data/raw/`, rebuild local artifacts via:

```bash
python src/data_preprocessing.py
python src/topic_clustering.py
python src/build_vectorstore.py
python tools/evaluate_agent_e2e.py
```

For optional OpenAI-compatible LLM integration, copy `.env.example` to `.env` and explicitly enable `allow_external_api=True`.

---

## 🔌 API Overview

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health and vectorstore readiness |
| `POST` | `/api/v1/retrieve` | 4-strategy hybrid retrieval with stage latency breakdown |
| `POST` | `/api/v1/chat` | Synchronous LangGraph multi-step agent endpoint |
| `POST` | `/api/v1/chat/stream` | Per-node Server-Sent Events (SSE) stream |
| `GET` | `/api/v1/analytics/overview` | Sentiment distribution, model metrics, and topic summary |
| `GET` | `/api/v1/eval/summary` | Retrieval ablation and 30-scenario E2E summary |
| `GET` | `/api/v1/traces/summary` | Redacted JSONL trace latency and tool stats |

---

## 📁 Project Structure

```text
ola-review-ai-platform/
├─ api/           # FastAPI + SSE streaming service
├─ app/           # AI Engineering Workbench & Classic Analytics Dashboard
├─ src/           # NLP modeling, BM25+RRF hybrid retrieval, reranker, LangGraph agent, eval
├─ tools/         # CLI demos and evaluation runners
├─ tests/         # 23 clean-clone test modules + 2 local-asset suites
├─ reports/       # Modeling, retrieval ablation, human Qrels, and E2E eval reports
├─ docs/          # Architecture and interface documentation
├─ data/          # Sanitized aggregate summaries and fixed eval query sets
├─ models/        # Sanitized aggregate model metrics snapshot
└─ assets/        # Figures and verified workbench screenshots
```

---

## ⚖️ Scope & License

- **Privacy & Evaluation Scope**: Raw reviews, local vectorstores, model weights, and `.env` secrets are excluded. The 36-query retrieval ablation uses structured weakly supervised relevance criteria, complemented by an initial 3-query / 19-pair human-graded subset.
- **Offline Default**: Runs deterministically offline by default; external LLM calls and optional LLM-as-a-Judge scoring require explicit opt-in and are never fabricated when disabled.
- **License**: [MIT License](LICENSE) · Changelog in [CHANGELOG.md](CHANGELOG.md).
