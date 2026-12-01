# Changelog

All notable engineering milestones for the **Ola Customer Experience AI Analysis Platform** are summarized below.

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
