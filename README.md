<p align="right"><strong>English</strong> | <a href="README_ZH.md">简体中文</a></p>

# Ola Customer Experience AI Analysis Platform

> **End-to-End Agentic RAG & NLP Engineering Platform: Hybrid Retrieval + Cross-Encoder Reranking · LangGraph Stateful Multi-Step Agent · 30-Scenario E2E Evaluation & JSONL Trace Observability · FastAPI SSE + Docker**  
> 面向 AI 应用开发工程实践的 Ola 网约车用户体验智能分析平台：覆盖多范式 NLP 情感建模、BM25+Dense RRF 混合检索与 Cross-Encoder 精排、LangGraph 有状态多步/多轮自修正 Agent、30 场景端到端自动化评估与全链路 Trace 可观测性，以及 FastAPI SSE + Docker 前后端解耦服务。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#10-how-to-run-tiered-reproducibility)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)](#6-langgraph-stateful-multi-step-agent--self-correction)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)](#8-fastapi--sse-service-docker--dual-workbenches)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](#level-c--one-command-docker-compose-stack)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Clean-Clone Tests](https://img.shields.io/badge/Clean--Clone%20Tests-219%20Passed%20(23%2F25%20Modules)-brightgreen)](#level-a--repository-inspection--clean-clone-unit-tests)

---

## 1. Project Overview & Architecture Evolution

Built on top of **3,578 cleaned English Ola Play Store customer reviews** (`negative = 1,888`, `neutral = 160`, `positive = 1,530`; rating mapping `1–2 -> negative`, `3 -> neutral`, `4–5 -> positive`), this project evolved in two clear engineering generations—moving from a rigorous **Baseline NLP + Single-Turn RAG system** to a **production-style Agentic RAG & LLM Engineering Platform** backed by controlled ablation experiments, fault-injected self-correction tests, structured telemetry, and decoupled REST/SSE serving.

| Engineering Layer | Baseline Architecture (`v1.0`) | Upgraded AI Engineering Platform (`v2.0`) | Verified Engineering Gain |
|---|---|---|---|
| **Retrieval Layer** | Single-path Dense retrieval (`all-MiniLM-L6-v2` + Chroma) | **Hybrid Okapi BM25 + Dense RRF + `ms-marco-MiniLM-L-6-v2` Cross-Encoder Reranker + Conservative Sentiment Metadata Filter** (`src/hybrid_retriever.py`, `src/reranker.py`) | 36-query ablation: `P@3: 0.8611 -> 1.0000`, `NDCG@5: 0.9086 -> 1.0000`, **`Top-1 Polarity Flip: 16.67% -> 0.00%`**; initial 3-query Human Gold Qrels subset: `NDCG@5: 0.3946 -> 0.6284`, `MRR: 0.3333 -> 0.6667` |
| **Agent & Reasoning** | Deterministic single-turn rule router + composition (`src/tool_router.py`, `src/ai_analyst_agent.py`) | **LangGraph 6-Node Stateful Multi-Step Agent** (`src/langgraph_analyst.py`): multi-tool compound reasoning, `MemorySaver` multi-turn memory, native OpenAI-compatible Tool Calling, Pydantic v2 structured output, **`grounding_guard -> revise_answer` Self-Correction loop (`max_retries=2`)** | Single-turn multi-tool compound analysis (e.g., comparing driver cancellations vs. payment refunds with 3 coordinated tools) + automatic recovery from injected citation/unsupported-claim hallucinations (`2/2 = 1.0000`, `0` false positives) |
| **Evaluation & Observability** | Weakly supervised 18-query IR check + 7-case rule guard | **30-Scenario 6-Category E2E Benchmark** (`src/evaluate_agent_e2e.py`) + **Thread-Safe JSONL TraceLogger** (`src/observability.py`) + opt-in RAGAS-style `LLMJudgeScore` | `overall_pass_rate = 1.0000` (30/30), `multi_step = 1.0000`, `multi_turn = 1.0000`, `refusal = 1.0000`, `self_correction = 1.0000`; `P50 = 263.44 ms / P95 = 517.13 ms`, `sensitive_leakage = 0` |
| **Serving & UI** | Monolithic local Streamlit Analytics Dashboard (`app/streamlit_app.py`) | **Decoupled FastAPI (`2.0.0`) + Real LangGraph SSE Streaming (`POST /api/v1/chat/stream`) + Docker Compose + 4-Tab AI Engineering Workbench** (`api/main.py`, `app/streamlit_v2_workbench.py`) | Streaming node-level progress + answer chunks, automatic local fallback when API is offline, zero regression on frozen Classic Analytics Dashboard (**219/219 clean-clone tests OK**) |

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Raw Play Store Reviews CSV (Local Only)"] --> B["Leak-Free Cleaning & 3-Class Labeling (src/data_preprocessing.py)"]
    B --> C1["Sentiment Modeling: TF-IDF / MiniLM+LR / DistilBERT Fine-Tuning"]
    B --> C2["Negative Topic Discovery: MiniLM + KMeans (k=7)"]
    C2 --> D["Chroma Dual Collections (ola_all_reviews / ola_negative_reviews)"]

    D --> E["Hybrid Retrieval Engine (src/hybrid_retriever.py + src/reranker.py)<br/>BM25 + Dense RRF -> Cross-Encoder Rerank -> Metadata Filter"]
    C1 --> F
    C2 --> F
    E --> F["LangGraph 6-Node Stateful Multi-Step Agent (src/langgraph_analyst.py)<br/>plan_and_select_tools -> execute_tools -> synthesize_answer -> grounding_guard"]
    F -- "Hallucination / Invalid Citation (retries < 2)" --> F2["revise_answer (Self-Correction Loop)"]
    F2 --> F
    F -- "Guard Passed" --> G["finalize_response + MemorySaver Checkpointer"]

    G --> H["JSONL Trace Observability & 30-Scenario E2E Eval<br/>(src/observability.py, src/evaluate_agent_e2e.py)"]
    E --> I["FastAPI + Real SSE Streaming Backend (api/main.py :8000)"]
    G --> I
    H --> I

    I --> J1["AI Engineering Workbench (app/streamlit_v2_workbench.py :8602)"]
    C1 --> J2["Classic Analytics Dashboard (app/streamlit_app.py :8601)"]
    E --> J2
```

---

## 3. Visual Showcase

### A. AI Engineering Workbench (`app/streamlit_v2_workbench.py` + Live FastAPI SSE)
All 5 screenshots below are real `1440×900` captures connected live to `api/main.py` (`http://127.0.0.1:8000`) in safe default mode (`deterministic_mock`, `external_api_called=False`).

#### 1) Hybrid Retrieval Ablation Overview & Live Playground (`123.87 ms` Warm CPU Latency)
![Retrieval Ablation Overview](assets/screenshots/ai_engineering_workbench/01_retrieval_ablation_overview.png)
![Retrieval Live Playground](assets/screenshots/ai_engineering_workbench/02_retrieval_live_playground.png)

#### 2) LangGraph Stateful Multi-Step Agent (Real FastAPI SSE Node Stream + 3-Tool Trace)
![LangGraph Multi-Step Agent](assets/screenshots/ai_engineering_workbench/03_langgraph_multi_step_agent.png)

#### 3) 30-Scenario E2E Evaluation, JSONL Trace Inspector & FastAPI / Docker Contract
![E2E Evaluation and Trace Inspector](assets/screenshots/ai_engineering_workbench/04_e2e_eval_and_trace_inspector.png)
![API Service and Docker](assets/screenshots/ai_engineering_workbench/05_api_service_and_docker.png)

### B. Classic Analytics Dashboard (`app/streamlit_app.py` — 18-Image Visual Gallery)
The original 7-tab Analytics Dashboard covering data distributions, multi-paradigm sentiment modeling, topic clustering, and deterministic single-turn routing remains intact and regression-free. Full gallery (23 screenshots total): [`assets/screenshots/README.md`](assets/screenshots/README.md).

![Project Overview](assets/screenshots/phase_7_7_1_final_dashboard/01_project_overview.png)
![Model Performance](assets/screenshots/phase_7_7_1_final_dashboard/03_model_performance.png)

---

## 4. Multi-Paradigm Sentiment Modeling & Topic Discovery

All modeling experiments enforce a deterministic 80/20 stratified split (`random_state = 42`), fitting vectorizers strictly on the training split to prevent data leakage (sanitized aggregate snapshot: [`models/public_model_metrics.json`](models/public_model_metrics.json)).

| Paradigm | Model | Accuracy | Macro F1 | Weighted F1 | Neutral Recall | Engineering Notes |
|---|---|---:|---:|---:|---:|---|
| TF-IDF Baseline | Logistic Regression (`balanced`) | 0.8310 | 0.6068 | 0.8346 | 0.0938 | `ngram=(1,2)`, `max_features=20000` |
| TF-IDF Baseline | Linear SVM (`balanced`) | 0.8492 | 0.5980 | 0.8400 | 0.0312 | High Accuracy masks low minority recall |
| TF-IDF Baseline | Random Forest (`balanced`) | 0.8450 | **0.6073** | 0.8370 | 0.0625 | Best TF-IDF model by Macro F1 |
| Embedding + Linear | MiniLM (`all-MiniLM-L6-v2`) + LR | 0.8198 | **0.6163** | 0.8422 | 0.1562 | **Embedding classification (not fine-tuning)** |
| Transformer Fine-Tuning | **DistilBERT (`distilbert-base-uncased`)** | **0.8547** | **0.6485** | **0.8609** | **0.1875** | **Custom PyTorch loop** (`AdamW`, class-weighted `CrossEntropyLoss`, CPU 2 epochs; *not* `transformers.Trainer`) |
| Binary Control *(neutral removed)* | TF-IDF + Logistic Regression | 0.9225 | **0.9215** | 0.9225 | N/A | Confirms scarce/ambiguous `rating=3` drives 3-class ceiling |

- **Negative Topic Discovery**: KMeans on 1,888 negative MiniLM embeddings (`k in [4, 8]`, `random_state = 42`) selects **`k = 7`** (`Silhouette = 0.1201`), surfacing driver cancellations, service/refund complaints, app login bugs, and mixed-language noise.
- Reports: [`model_evaluation_report_zh.md`](reports/model_evaluation_report_zh.md), [`embedding_model_report_zh.md`](reports/embedding_model_report_zh.md), [`distilbert_finetuning_report_zh.md`](reports/distilbert_finetuning_report_zh.md), [`binary_sentiment_report_zh.md`](reports/binary_sentiment_report_zh.md), [`topic_clustering_report_zh.md`](reports/topic_clustering_report_zh.md).

---

## 5. Hybrid Retrieval, Cross-Encoder Reranking & Controlled Ablation

Baseline single-path Dense retrieval suffered from **polarity-inversion bad cases** (e.g., querying `"good smooth ride experience"` returned negative complaints sharing `"ride"`/`"experience"` tokens at Top-1) and missed exact lexical/technical tokens (`otp`, `2000`, `wallet`).

Implemented in [`src/hybrid_retriever.py`](src/hybrid_retriever.py) and [`src/reranker.py`](src/reranker.py):
1. **Zero-dependency Okapi BM25 index** preserving negation tokens (`not`, `no`, `unable`) and numeric/domain keywords.
2. **Weighted Reciprocal Rank Fusion (RRF)** combining Dense Chroma candidates and BM25 candidates (`candidate_k = 20`).
3. **Cross-Encoder Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, offline local snapshot priority + safe fallback on missing model).
4. **Conservative Query Metadata Filter**: applies `sentiment_label` filtering only on unambiguous single-polarity queries, automatically falling back to unfiltered retrieval if candidates fall short.

### 36-Query 4-Strategy Ablation (`ola_all_reviews`, Structured Weakly Supervised)

| Strategy | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate | Latency P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` *(Baseline)* | 0.8611 | 0.8722 | 0.9120 | 0.9086 | 0.8722 | 16.67% | 17.80 / 21.12 |
| `hybrid` *(BM25 + Dense RRF)* | 0.8796 | 0.8667 | 0.9074 | 0.9095 | 0.8667 | 16.67% | 20.63 / 28.99 |
| `hybrid_rerank` *(+ Cross-Encoder)* | 0.9259 | 0.9278 | 0.9514 | 0.9503 | 0.9278 | 8.33% | 116.82 / 179.92 |
| **`hybrid_rerank_filter`** *(Full)* | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.00%** | 210.13 / 279.73 |

- **Initial Human Gold Qrels Subset (3 Queries / 19 Manually Graded Pairs, TREC `unjudged=0`)**: Confirmed the ranking gain under human relevance judgments—`dense` (`P@3 = 0.2222`, `MRR = 0.3333`, `NDCG@5 = 0.3946`) → `hybrid_rerank` (`P@3 = 0.4444`, `MRR = 0.6667`, `NDCG@5 = 0.6284`).
- Reports: [`retrieval_ablation_v2_report_zh.md`](reports/retrieval_ablation_v2_report_zh.md), [`retrieval_gold_eval_v2_report_zh.md`](reports/retrieval_gold_eval_v2_report_zh.md), [`retrieval_ablation_v2_results.json`](reports/retrieval_ablation_v2_results.json).

---

## 6. LangGraph Stateful Multi-Step Agent & Self-Correction

Implemented in [`src/langgraph_analyst.py`](src/langgraph_analyst.py) (alongside the preserved baseline single-turn router [`src/tool_router.py`](src/tool_router.py) and orchestrator [`src/ai_analyst_agent.py`](src/ai_analyst_agent.py)):

- **Explicit 6-Node `StateGraph`**: `plan_and_select_tools` → `execute_tools` → `synthesize_answer` → `grounding_guard` → *(conditional edge on violation, `max_retries=2`)* `revise_answer` → `finalize_response`.
- **Single-Turn Multi-Tool Compound Reasoning**: Complex comparative questions (e.g., *"Compare driver cancellation vs. payment refund complaints with evidence and improvement priorities"*) coordinate multiple tools in one turn (`get_negative_topics` + parallel/chained `search_reviews_v2` calls with evidence deduplication).
- **Multi-Turn Memory (`MemorySaver`)**: Maintains `thread_id`-scoped conversation history and resolves follow-up pronouns/references across turns.
- **Native Tool Calling & Pydantic v2 Contracts**: Defines OpenAI-compatible `OPENAI_TOOL_SCHEMAS`, validates drafts with `StructuredAnalystDraft` / `GroundingGuardVerdict`, enforces `allow_external_api=False` safe default (`deterministic_mock`), and redacts credential-like patterns (`[REDACTED]`).

---

## 7. 30-Scenario E2E Evaluation & JSONL Trace Observability

Implemented in [`src/observability.py`](src/observability.py) and [`src/evaluate_agent_e2e.py`](src/evaluate_agent_e2e.py) against the fixed bilingual benchmark [`data/processed/agent_e2e_eval_queries_v2.json`](data/processed/agent_e2e_eval_queries_v2.json):

| Category | Cases | Pass Rate | Tool Accuracy | Citation Valid | Faithfulness | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|---:|
| `single_aspect_rag` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| `multi_tool_compound` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.17 |
| `multi_turn_memory` | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.88 |
| `analytics_governance` | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| `self_correction_fault_injection` | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.00 |
| `out_of_scope_refusal` | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 |
| **Overall (30 Scenarios)** | **30** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.60** |

- **Telemetry Summary**: `latency_p50_ms = 263.44 ms`, `latency_p95_ms = 517.13 ms`, `self_correction_recovery_rate = 1.0000` (2/2 fault-injected cases repaired, 0 false positives across 28 normal cases), `external_api_called_count = 0`, `sensitive_leakage_count = 0`.
- **Opt-in LLM-as-a-Judge**: Supports RAGAS-style 3-dimension rubric (`faithfulness`, `answer_relevance`, `context_utilization`) via `--enable-llm-judge --allow-external-api`; never fabricates scores when disabled (`llm_judge_executed = False`).
- Full report: [`reports/agent_e2e_eval_v2_report_zh.md`](reports/agent_e2e_eval_v2_report_zh.md), [`reports/agent_e2e_eval_v2_results.json`](reports/agent_e2e_eval_v2_results.json).

---

## 8. FastAPI + SSE Service, Docker & Dual Workbenches

Implemented in [`api/main.py`](api/main.py), [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), and [`app/streamlit_v2_workbench.py`](app/streamlit_v2_workbench.py):

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health (`version: 2.0.0`), vectorstore availability & live trace count |
| `POST` | `/api/v1/retrieve` | Hybrid Retrieval across all 4 ablation strategies with per-stage latency timings |
| `POST` | `/api/v1/chat` | Synchronous LangGraph Multi-Step Agent execution with JSONL Trace logging |
| `POST` | `/api/v1/chat/stream` | Real LangGraph `StateGraph.stream(stream_mode="updates")` **SSE** streaming (`trace_start`, `node_update`, `answer_chunk`, `final`, `done`) |
| `GET` | `/api/v1/analytics/overview` | Sentiment distribution, Macro F1 table & negative topic summary |
| `GET` | `/api/v1/eval/summary` | Retrieval ablation & 30-scenario E2E evaluation summary (`/api/v1/eval/v2-summary` alias supported) |
| `GET` | `/api/v1/traces/summary` | JSONL Trace aggregation (`live`, `eval`, or `all`: P50/P95 latency, cost, tool distribution) |

---

## 9. All Curated Evaluation Reports

| Evaluation Artifact | Scope | Report Link |
|---|---|---|
| 36-Query Hybrid Retrieval Ablation | 4 strategies on `ola_all_reviews` (weakly supervised) | [`reports/retrieval_ablation_v2_report_zh.md`](reports/retrieval_ablation_v2_report_zh.md) |
| Initial Human Gold Qrels Eval | 3 queries / 19 manually graded pairs (TREC `unjudged=0`) | [`reports/retrieval_gold_eval_v2_report_zh.md`](reports/retrieval_gold_eval_v2_report_zh.md) |
| 30-Scenario Agent E2E & Telemetry | 6 categories + JSONL Trace summary | [`reports/agent_e2e_eval_v2_report_zh.md`](reports/agent_e2e_eval_v2_report_zh.md) |
| Real External API Smoke Validation | 3 fixed queries via DeepSeek (`deepseek-v4-pro`) | [`reports/real_api_summary_validation_summary_zh.md`](reports/real_api_summary_validation_summary_zh.md) |
| Baseline Summary Guard & Router/Orchestrator Evals | 48-query Router + 32-query Single-Turn Orchestrator | [`reports/summary_quality_evaluation_report_zh.md`](reports/summary_quality_evaluation_report_zh.md), [`reports/tool_router_eval_summary.md`](reports/tool_router_eval_summary.md), [`reports/ai_analyst_agent_eval_summary.md`](reports/ai_analyst_agent_eval_summary.md) |

---

## 10. How to Run (Tiered Reproducibility)

Because raw third-party reviews, model weights, and local Chroma binaries are intentionally excluded for privacy and lightweight Git hygiene, reproducibility is structured into clear levels.

### Prerequisites
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Level A — Clean-Clone Unit Tests & CLI Demos *(Works Immediately Without Raw Data or API Key)*
Run all **23 self-contained unit test modules (219 tests passed, 0 failures)**:
```bash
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

Run the single-turn CLI demo immediately:
```bash
python tools/run_ai_analyst_agent_demo.py
```

> **Asset-Dependent Tests Note**: Two additional test modules (`tests.test_dashboard_data` — 6/14 cases; `tests.test_summary_quality_evaluation` — 1/12 cases) intentionally assert against locally generated review-level CSVs and raw-evidence JSONs and are **not** hidden with `unittest.skip`. They pass in full once local assets are built in Level D.

### Level B — Decoupled FastAPI + AI Engineering Workbench (Local Stack)
```bash
# Terminal 1 — FastAPI + SSE Backend (Docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — AI Engineering Workbench (http://127.0.0.1:8602)
streamlit run app/streamlit_v2_workbench.py --server.address=127.0.0.1 --server.port=8602

# Optional — Classic Analytics Dashboard (http://127.0.0.1:8601)
streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8601
# Windows shortcuts: run_v2_stack.bat  /  run_app.bat
```

### Level C — One-Command Docker Compose Stack
```bash
docker compose up --build
# FastAPI Swagger Docs:      http://127.0.0.1:8000/docs
# AI Engineering Workbench:  http://127.0.0.1:8602
```

### Level D — Local Vectorstore Rebuild & Live Retrieval / LangGraph Demo
1. Place a legitimately obtained `OlaCustomerReviews.csv` in `data/raw/OlaCustomerReviews.csv`.
2. Build cleaned data, topics, and Chroma collections:
   ```bash
   python src/data_preprocessing.py
   python src/topic_clustering.py
   python src/build_vectorstore.py
   ```
3. Run live LangGraph multi-step demo or full 30-scenario E2E evaluation:
   ```bash
   python tools/run_langgraph_analyst_demo.py
   python tools/evaluate_agent_e2e.py
   ```

### Level E — Optional External OpenAI-Compatible API Mode & Model Retraining
1. Copy `.env.example` to `.env` (`.env` is gitignored) and configure `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`.
2. Explicitly opt in via UI checkbox (`allow_external_api=True`) or `--enable-llm-judge --allow-external-api`.
3. Retrain sentiment models locally if desired (`src/train_baseline_models.py`, `src/train_embedding_model.py`, `src/finetune_distilbert.py`, `src/binary_sentiment_experiment.py`).

---

## 11. Repository Structure

```text
ola-review-ai-platform/
├─ api/
│  └─ main.py                           # FastAPI + real LangGraph SSE streaming service (:8000)
├─ app/
│  ├─ streamlit_v2_workbench.py         # 4-tab AI Engineering Workbench (:8602, FastAPI/SSE client)
│  └─ streamlit_app.py                  # 7-tab Classic Analytics Dashboard (:8601, visually frozen)
├─ src/                                 # NLP modeling, Hybrid+Rerank RAG, LangGraph Agent, Trace & E2E Eval
├─ tools/                               # CLI demos, Gold Qrels evaluator & 30-scenario E2E runner
├─ tests/                               # 25 test modules (23 clean-clone modules = 219 tests + 2 asset suites)
├─ docs/                                # Agent Orchestrator feasibility & interface architecture docs
├─ reports/                             # Curated modeling, retrieval ablation, E2E eval & guard reports
├─ data/processed/                      # Aggregate summary + fixed 18/36/30 evaluation query sets only
├─ models/public_model_metrics.json     # Sanitized aggregate modeling metrics (0 paths, 0 review IDs)
├─ assets/
│  ├─ figures/                          # 14 modeling & topic clustering figures
│  └─ screenshots/
│     ├─ ai_engineering_workbench/      # 5 verified AI Engineering Workbench screenshots
│     └─ phase_7_7_1_final_dashboard/   # 18 verified Classic Analytics Dashboard screenshots
├─ Dockerfile / docker-compose.yml / .dockerignore
├─ run_v2_stack.bat / run_app.bat
├─ .env.example / .gitignore / CHANGELOG.md / LICENSE / requirements.txt
└─ README.md / README_ZH.md
```

---

## 12. Data Privacy, Security & Honest Capability Boundaries

- **Zero Raw Data / Secrets Distributed**: Raw CSVs (`data/raw/`), review-level CSVs, `retrieval_gold_annotation_pool_v2.csv`, `retrieval_gold_qrels_v2.json`, `.npy` embeddings, `models/distilbert/`, `vectorstore/chroma/`, `logs/*.jsonl`, and `.env` are strictly excluded via `.gitignore`.
- **Local Portfolio Engineering Stack (Not Cloud Production)**: Containerized with Docker Compose for local reproducibility; does not include multi-tenant authentication, cloud secret managers, or distributed tracing backends.
- **Transparent Evaluation Scopes**:
  - 36-query retrieval ablation uses structured weakly supervised relevance criteria; human relevance ranking gain is verified on an initial 3-query / 19-pair TREC Gold Qrels subset (`tools/evaluate_gold_qrels.py` supports scaling to the full 338-pair pool).
  - 30-scenario E2E evaluation defaults to `deterministic_mock` (`external_api_called=0`) to verify multi-tool orchestration, memory, citation validity, and fault-injected self-correction deterministically; semantic LLM-as-a-Judge is opt-in and never fabricated when disabled.
  - Real external API validation via DeepSeek covers 3 fixed smoke queries.

---

## License

Code and documentation authored in this repository are licensed under the [MIT License](LICENSE).
