# Changelog

All notable engineering milestones for the **Ola Customer Experience AI Analysis Platform** are summarized below.

## [v2.0.0] — Agentic RAG, Hybrid Reranking, E2E Observability & FastAPI SSE Service
- **Hybrid Retrieval + Cross-Encoder Reranker + Metadata Filter** (`src/hybrid_retriever.py`, `src/reranker.py`, `src/evaluate_retrieval_v2.py`, `tools/evaluate_gold_qrels.py`):
  - Added deterministic Okapi BM25 index + weighted Reciprocal Rank Fusion (RRF) + local-cache-first `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking + conservative sentiment metadata filter.
  - Completed 36-query 4-strategy ablation on `ola_all_reviews`: improved `Precision@3` from `0.8611` to `1.0000`, `NDCG@5` from `0.9086` to `1.0000`, and eliminated `Top-1 Polarity Flip Rate` (`16.67% -> 0.00%`); verified ranking gain trend on an initial 3-query / 19-pair human Gold Qrels subset (`NDCG@5: 0.3946 -> 0.6284`, `MRR: 0.3333 -> 0.6667`, TREC `unjudged=0`).
- **LangGraph Stateful Multi-Step Agent** (`src/langgraph_analyst.py`, `tools/run_langgraph_analyst_demo.py`):
  - Added explicit 6-node `langgraph==1.2.24` `StateGraph` (`plan_and_select_tools -> execute_tools -> synthesize_answer -> grounding_guard -> revise_answer [conditional loop, max_retries=2] -> finalize_response`), `MemorySaver` multi-turn session checkpointing, native OpenAI-compatible Function Calling, Pydantic v2 structured output, and safe `deterministic_mock` default while preserving the single-turn orchestrator untouched.
- **30-Scenario E2E Evaluation & JSONL Trace Observability** (`src/observability.py`, `src/evaluate_agent_e2e.py`, `tools/evaluate_agent_e2e.py`):
  - Built thread-safe JSONL `TraceLogger` + token cost estimation + latency/guard aggregation (`P50 = 263.44 ms`, `P95 = 517.13 ms`) and a 30-scenario 6-category bilingual E2E benchmark (`overall_pass_rate = 1.0000`, `self_correction_recovery_rate = 1.0000`, `refusal_accuracy = 1.0000`, opt-in RAGAS-style LLM-as-a-Judge).
- **Decoupled FastAPI + SSE Backend, Docker Stack & AI Engineering Workbench** (`api/main.py`, `app/streamlit_v2_workbench.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `run_v2_stack.bat`):
  - Added FastAPI (`0.136.3`) + Uvicorn (`0.48.0`) backend exposing `/health`, `/api/v1/retrieve`, `/api/v1/chat`, real LangGraph SSE `/api/v1/chat/stream`, `/api/v1/analytics/overview`, `/api/v1/eval/summary`, and `/api/v1/traces/summary`.
  - Built the 4-tab **AI Engineering Workbench** (`app/streamlit_v2_workbench.py`) with 5 verified `1440×900` live-browser screenshots (`assets/screenshots/ai_engineering_workbench/`) while keeping the frozen Classic Analytics Dashboard (`app/streamlit_app.py`) unchanged.
  - Expanded clean-clone unit test suite to **23 self-contained modules (219 passed tests, 0 failures)**.

## [v1.0.0-public] — Public Release Candidate
- Packaged clean, whitelisted public repository with strict data/secret boundaries (no raw review CSVs, model weights, vectorstore binaries, or `.env` secrets).
- Added sanitized aggregate metrics (`models/public_model_metrics.json`), curated public evaluation reports, 14 modeling/clustering figures, and 18 verified Dashboard screenshots.
- Added MIT `LICENSE`, portable `README.md` with tiered reproducibility instructions, and clean-clone test verification.

## [v0.9.0] — Dashboard Product-Style Redesign & Visual Freeze
- Rebuilt local Streamlit workbench (`app/streamlit_app.py`) across 7 interactive tabs: Project Overview, Model Performance, Negative Topics, Retrieval Evaluation, RAG Summary Demo, AI Analyst, and Quality & Safety.
- Standardized two-column Evidence Inspector cards across RAG Summary Demo and AI Analyst, added display-only topic label cleanup without mutating underlying payloads, and refined text metric card wrapping.
- Captured and visually verified all 18 official Dashboard screenshots under `assets/screenshots/phase_7_7_1_final_dashboard/`.

## [v0.8.0] — Deterministic Tool Router & Lightweight Single-Turn AI Analyst Orchestrator
- Implemented deterministic rule-based Tool Router (`src/tool_router.py`) and 8 local tools (`src/agent_tools.py`) with strict parameter clamping, `unknown` intent fallback, and zero external API calls by default.
- Evaluated Tool Router on a fixed 48-query bilingual set (`intent_accuracy = 1.0000`, `selected_tool_accuracy = 1.0000`, `unknown_fallback_accuracy = 1.0000` after context disambiguation).
- Built lightweight single-turn AI Analyst Orchestrator (`src/ai_analyst_agent.py`) unifying output schema (`answer`, `evidence`, `metrics`, `warnings`, `limitations`, `source_trace`) with explicit `is_full_agent=False` and `external_api_called=False` boundaries.
- Evaluated AI Analyst Orchestrator on a fixed 32-query bilingual set (`schema_validity_rate = 1.0000`, `intent_accuracy = 1.0000`, `sensitive_leakage_count = 0`).

## [v0.7.0] — Grounded RAG Summary, OpenAI-Compatible API Mode & Quality Guard
- Built evidence-grounded RAG summary pipeline (`src/llm_summarizer.py`, `src/rag_pipeline.py`) with safe `mock` default mode and majority-sentiment handling for mixed evidence.
- Added optional OpenAI-compatible API mode with strict JSON parsing, `review_id` citation verification, automatic fallback to mock mode, and explicit UI confirmation gates.
- Implemented rule-based Summary Quality Guard (`src/evaluate_summary_quality.py`) checking citation validity, schema consistency, unsupported claims, empty-evidence handling, and mixed-evidence warnings.
- Completed 3-query real API smoke validation (DeepSeek OpenAI-compatible endpoint) and prompt guard revision raising `mixed_evidence_warning_coverage` from `0.5000` to `1.0000`.

## [v0.5.0] — Vector Retrieval Layer & Weakly Supervised Retrieval Evaluation
- Built dual-collection local Chroma vectorstore (`ola_all_reviews`: 3,578 docs; `ola_negative_reviews`: 1,888 docs) using `sentence-transformers/all-MiniLM-L6-v2` (`src/build_vectorstore.py`, `src/rag_engine.py`).
- Established 18-query weakly supervised retrieval evaluation (`src/evaluate_retrieval.py`): `ola_all_reviews` achieved `Precision@3 = 0.8889`, `Precision@5 = 0.9333`, `Hit@5 = 1.0000`, `MRR = 0.9630`; `ola_negative_reviews` suitable complaint subset achieved `1.0000` across all metrics.

## [v0.4.0] — Exploratory Negative Topic Clustering
- Clustered 1,888 negative reviews using MiniLM embeddings + KMeans (`k in [4, 8]`, `random_state = 42`), selecting `k = 7` by best Silhouette Score (`0.1201`) with TF-IDF cluster keyword extraction (`src/topic_clustering.py`).

## [v0.3.0] — Multi-Paradigm Sentiment Modeling & Binary Control Experiment
- Built leak-free 80/20 stratified train/test pipeline (`random_state = 42`) mapping ratings 1–2 -> `negative`, 3 -> `neutral`, 4–5 -> `positive`, optimizing by **Macro F1**.
- Trained TF-IDF baselines (`src/train_baseline_models.py`, best Macro F1 = `0.6073` Random Forest), MiniLM embedding + Logistic Regression (`src/train_embedding_model.py`, Macro F1 = `0.6163`), and custom PyTorch DistilBERT true fine-tuning (`src/finetune_distilbert.py`, Macro F1 = `0.6485`).
- Verified `neutral` class scarcity/ambiguity as the primary 3-class bottleneck via a negative-vs-positive binary control experiment (`src/binary_sentiment_experiment.py`, TF-IDF + LR Macro F1 = `0.9215`).

## [v0.1.0] — Data Preprocessing & Engineering Foundation
- Established reproducible data preprocessing (`src/data_preprocessing.py`), centralized configuration (`src/config.py`), and modular unit test foundation for 3,578 cleaned English reviews.
