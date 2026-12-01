<p align="right"><strong>English</strong> | <a href="README_ZH.md">简体中文</a></p>

# Ola Customer Experience AI Analysis Platform

> **End-to-End NLP + Grounded RAG + Explainable Single-Turn AI Analyst Workbench**  
> 基于 NLP 情感建模、探索性主题聚类、Chroma 语义检索、证据受限 RAG 总结与确定性工具路由的 Ola 网约车用户评论智能分析平台。

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#how-to-run-tiered-reproducibility)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?logo=streamlit&logoColor=white)](#dashboard-showcase)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Clean-Clone Tests](https://img.shields.io/badge/Clean--Clone%20Tests-195%20Passed%20(19%2F21%20Modules)-brightgreen)](#level-a--repository-inspection--clean-clone-unit-tests)

---

## 1. Project Overview

This repository presents an upgraded, engineering-focused AI application portfolio built on top of an earlier graduate course project analyzing **Ola Play Store customer reviews**. Rather than chaining hype frameworks, the system prioritizes **leak-free modeling, evidence-grounded RAG, deterministic safety guards, transparent evaluation, and reproducible engineering boundaries**.

- **Dataset Scope**: 3,578 cleaned English reviews (`negative = 1,888`, `neutral = 160`, `positive = 1,530`; rating mapping `1–2 -> negative`, `3 -> neutral`, `4–5 -> positive`).
- **Core Capabilities**:
  - Multi-paradigm sentiment classification (**TF-IDF baselines**, **MiniLM embedding + LR**, **DistilBERT true fine-tuning**, and **negative vs. positive binary control**).
  - Unsupervised negative topic discovery (**MiniLM embeddings + KMeans `k=7`**).
  - Dual-collection local vector retrieval (**Chroma** + `all-MiniLM-L6-v2`) with **weakly supervised retrieval evaluation**.
  - **Evidence-grounded RAG summary layer** (`mock` safe default + optional OpenAI-compatible API mode with JSON parsing, citation validation, fallback, and explicit UI confirmation).
  - **Deterministic rule-based Tool Router** + **lightweight single-turn AI Analyst Orchestrator** (unified schema with `answer`, `evidence`, `metrics`, `warnings`, `limitations`, and `source_trace`).
  - **7-tab local Streamlit Dashboard** (`app/streamlit_app.py`) with visually verified layout and 18 official screenshots.

---

## 2. Key Results

All metrics below are sourced directly from verified local evaluation runs (sanitized aggregate snapshot: [`models/public_model_metrics.json`](models/public_model_metrics.json)).

| Subsystem | Evaluation Scope | Verified Headline Metrics | Honest Boundary |
|---|---|---|---|
| **3-Class Sentiment** | 80/20 stratified split (`n=3,578`, `seed=42`) | **DistilBERT Fine-Tuning Macro F1 = `0.6485`** (`Acc = 0.8547`, `Weighted F1 = 0.8609`) vs. MiniLM+LR `0.6163` vs. TF-IDF RF `0.6073` | `neutral` (`n=160`, test `32`) is scarce & semantically ambiguous; Macro F1 prioritized over Accuracy |
| **Binary Control** | `negative` vs. `positive` (`n=3,418`, neutral removed) | **TF-IDF + LR Macro F1 = `0.9215`** (`Acc = 0.9225`) | Control experiment proving `neutral` ambiguity is the primary 3-class bottleneck; does not replace 3-class |
| **Negative Topics** | KMeans on 1,888 negative reviews (`k in [4, 8]`) | Best **`k = 7`**, `Silhouette = 0.1201` (driver cancellation, service/refund, app login, mixed-language noise, etc.) | Exploratory unsupervised clustering, not a human-labeled gold taxonomy |
| **Chroma Retrieval** | 18 fixed queries (`ola_all_reviews` / `ola_negative_reviews`) | `ola_all_reviews`: `P@3 = 0.8889`, `P@5 = 0.9333`, `Hit@5 = 1.0000`, `MRR = 0.9630`; `ola_negative_reviews` suitable subset (15 queries): `1.0000` | **Weakly supervised** via sentiment/keyword/topic metadata; not a human-annotated gold IR benchmark |
| **Summary Quality Guard** | 7 local mock + fake-API summary examples | `citation_validity = 1.0000`, `schema_consistency = 1.0000`, `unsupported_claim = 0.0000`, `mixed_evidence_warning_coverage = 0.7500` | Lightweight rule-based engineering guard, not a full hallucination benchmark |
| **Real API Smoke Validation** | 3 fixed queries via DeepSeek (`deepseek-v4-pro`, `temp=0.0`) | `citation_validity = 1.0000`, `schema_consistency = 1.0000`, `unsupported_claim = 0.0000`, `mixed_evidence_warning_coverage = 1.0000` *(after prompt guard revision)* | **3-query smoke validation only**, not a broad RAG benchmark or manual evaluation |
| **Tool Router Eval** | Fixed 48-query bilingual set (`24 zh / 24 en`, 8 intents) | `intent_accuracy = 1.0000`, `selected_tool_accuracy = 1.0000`, `unknown_fallback = 1.0000`, `external_api_called = 0` | Fixed query set evaluation for deterministic rules; not open-domain semantic routing |
| **AI Analyst Eval** | Fixed 32-query bilingual set (`16 zh / 16 en`, 8 intents) | `schema_validity = 1.0000`, `intent_accuracy = 1.0000`, `answer_non_empty = 1.0000`, `sensitive_leakage = 0`, `is_full_agent_true = 0` | Single-turn deterministic composition; checks structure & source trace, not open-domain semantics |

---

## 3. Architecture / Pipeline

```mermaid
flowchart TD
    A["Raw Reviews CSV (Local Only)"] --> B["Data Cleaning & 3-Class Labeling (src/data_preprocessing.py)"]
    B --> C1["3-Class & Binary Sentiment Models (TF-IDF / MiniLM+LR / DistilBERT)"]
    B --> C2["Negative Topic Clustering (MiniLM + KMeans k=7)"]
    C2 --> D["Chroma Dual-Collection Vectorstore (ola_all_reviews / ola_negative_reviews)"]
    D --> E["Semantic Retrieval & Weakly Supervised Eval (src/rag_engine.py, src/evaluate_retrieval.py)"]
    E --> F["Grounded RAG Summary + Quality Guard (src/llm_summarizer.py, src/rag_pipeline.py)"]
    F --> G["Deterministic Tool Router & Local Tools (src/tool_router.py, src/agent_tools.py)"]
    C1 --> G
    C2 --> G
    G --> H["Lightweight Single-Turn AI Analyst Orchestrator (src/ai_analyst_agent.py)"]
    H --> I["7-Tab Local Streamlit Workbench (app/streamlit_app.py)"]
    F --> I
```

---

## 4. Modeling

All experiments share the same deterministic 80/20 stratified split (`random_state = 42`), with all vectorizers fit **strictly on the training set** to prevent data leakage.

| Paradigm | Model | Accuracy | Macro F1 | Weighted F1 | Neutral Recall | Training Notes |
|---|---|---:|---:|---:|---:|---|
| TF-IDF Baseline | Logistic Regression (`balanced`) | 0.8310 | 0.6068 | 0.8346 | 0.0938 | `ngram=(1,2)`, `max_features=20000` |
| TF-IDF Baseline | Linear SVM (`balanced`) | 0.8492 | 0.5980 | 0.8400 | 0.0312 | High Accuracy, low neutral recall |
| TF-IDF Baseline | Random Forest (`balanced`) | 0.8450 | **0.6073** | 0.8370 | 0.0625 | Best Phase 2 model by Macro F1 |
| Embedding + Linear | MiniLM (`all-MiniLM-L6-v2`) + LR | 0.8198 | **0.6163** | 0.8422 | 0.1562 | **Embedding classification (not fine-tuning)** |
| Transformer Fine-Tuning | **DistilBERT (`distilbert-base-uncased`)** | **0.8547** | **0.6485** | **0.8609** | **0.1875** | **Custom PyTorch training loop** (`AdamW`, class-weighted `CrossEntropyLoss`, CPU 2 epochs; *not* `transformers.Trainer`) |
| Binary Control *(neutral removed)* | TF-IDF + Logistic Regression | 0.9225 | **0.9215** | 0.9225 | N/A | Confirms `rating=3` ambiguity drives 3-class ceiling |

See detailed Chinese modeling reports:
- [`reports/model_evaluation_report_zh.md`](reports/model_evaluation_report_zh.md)
- [`reports/embedding_model_report_zh.md`](reports/embedding_model_report_zh.md)
- [`reports/distilbert_finetuning_report_zh.md`](reports/distilbert_finetuning_report_zh.md)
- [`reports/binary_sentiment_report_zh.md`](reports/binary_sentiment_report_zh.md)

---

## 5. Retrieval + RAG

- **Dual Collections (`src/build_vectorstore.py`, `src/rag_engine.py`)**:
  - `ola_all_reviews` (3,578 reviews, enriched with negative topic metadata)
  - `ola_negative_reviews` (1,888 negative reviews for focused complaint lookup)
- **Grounded Summary Layer (`src/llm_summarizer.py`, `src/rag_pipeline.py`)**:
  - **Default Safe Mock Mode**: `generation_mode="mock"` requires zero API keys and uses majority-sentiment evidence rules to prevent positive queries with mixed retrieved results from being misframed as pure complaints.
  - **Optional OpenAI-Compatible API Mode**: Reads `LLM_API_KEY` (fallback `OPENAI_API_KEY`), `LLM_BASE_URL`, and `LLM_MODEL` from local `.env`, enforces strict JSON output, validates every cited `review_id` against `retrieved_reviews`, warns on mixed evidence / top-1 polarity conflicts, and falls back gracefully to mock mode on parse or network failure.
  - **UI Safety Gate**: External API execution in Streamlit is disabled by default (`allow_external_api=False`) and requires explicit user checkbox confirmation.

---

## 6. Deterministic Tool Router

Implemented in [`src/tool_router.py`](src/tool_router.py) and [`src/agent_tools.py`](src/agent_tools.py) with **zero external orchestration framework dependencies**:

- Classifies bilingual (`zh` / `en`) queries into 8 deterministic intents: `project_overview`, `model_performance`, `negative_topics`, `retrieval_search`, `rag_summary`, `quality_safety`, `limitations`, and `unknown`.
- Maps 7 supported intents to explicit local tools (`get_retrieval_evaluation_tool` also exists in `src/agent_tools.py` as an unrouted helper).
- Clamps `top_k` to `[1, 10]`, validates collection names (`ola_all_reviews` / `ola_negative_reviews`), uses lazy imports so heavy Chroma/embedding dependencies load only when needed, returns safe project-scope fallback for `unknown` queries without calling any tool, and keeps `external_api_called=False`.

---

## 7. Lightweight Single-Turn AI Analyst Orchestrator

Implemented in [`src/ai_analyst_agent.py`](src/ai_analyst_agent.py) on top of `route_query()`:

- Normalizes heterogeneous tool outputs into a stable contract: `agent_type`, `is_full_agent` (always `False`), `query`, `intent`, `selected_tool`, `answer`, `evidence`, `metrics`, `warnings`, `limitations`, `external_api_called` (always `False`), `source_trace`, and `status`.
- Redacts credential-like patterns from any unexpected runtime errors/warnings (`[REDACTED]`).
- **Why No LangChain / LangGraph?** Single-turn deterministic routing + response composition is simpler, faster, 100% unit-testable, and far easier to audit in plain Python. See architectural trade-off docs:
  - [`docs/AGENT_ORCHESTRATOR_FEASIBILITY.md`](docs/AGENT_ORCHESTRATOR_FEASIBILITY.md)
  - [`docs/AGENT_ORCHESTRATOR_INTERFACE_DRAFT.md`](docs/AGENT_ORCHESTRATOR_INTERFACE_DRAFT.md)

---

## 8. Evaluation

| Evaluation Artifact | Type & Scope | Report Link |
|---|---|---|
| Negative Topic Clustering | Unsupervised KMeans (`k=7`, Silhouette `0.1201`) | [`reports/topic_clustering_report_zh.md`](reports/topic_clustering_report_zh.md) |
| Retrieval Layer & Weakly Supervised Eval | 18 fixed queries across 2 Chroma collections | [`reports/rag_retrieval_report_zh.md`](reports/rag_retrieval_report_zh.md), [`reports/retrieval_evaluation_summary_zh.md`](reports/retrieval_evaluation_summary_zh.md) |
| Grounded Summary & Quality Guard | 7 local mock + fake-API examples (rule-based guard) | [`reports/llm_summary_report_zh.md`](reports/llm_summary_report_zh.md), [`reports/summary_quality_evaluation_report_zh.md`](reports/summary_quality_evaluation_report_zh.md) |
| Real External API Smoke Validation | 3 fixed queries via DeepSeek (`deepseek-v4-pro`) | [`reports/real_api_summary_validation_summary_zh.md`](reports/real_api_summary_validation_summary_zh.md) |
| Deterministic Tool Router Eval | 48 fixed bilingual queries (`intent-only`) | [`reports/tool_router_eval_summary.md`](reports/tool_router_eval_summary.md), [`reports/tool_router_eval_results.json`](reports/tool_router_eval_results.json) |
| Single-Turn AI Analyst Eval | 32 fixed bilingual queries (`schema / safety / fallback`) | [`reports/ai_analyst_agent_eval_summary.md`](reports/ai_analyst_agent_eval_summary.md), [`reports/ai_analyst_agent_eval_results.json`](reports/ai_analyst_agent_eval_results.json) |

---

## 9. Dashboard Showcase

All screenshots below are real captures from the local Streamlit workbench (`app/streamlit_app.py`, visually verified). See all **18 official screenshots** in [`assets/screenshots/README.md`](assets/screenshots/README.md).

### Project Overview & Model Performance
![Project Overview](assets/screenshots/phase_7_7_1_final_dashboard/01_project_overview.png)
![Model Performance](assets/screenshots/phase_7_7_1_final_dashboard/03_model_performance.png)

### Weakly Supervised Retrieval Evaluation & Grounded RAG Summary Demo
![Retrieval Evaluation Overview](assets/screenshots/phase_7_7_1_final_dashboard/05_retrieval_evaluation_overview.png)
![RAG Summary Demo](assets/screenshots/phase_7_7_1_final_dashboard/07_rag_summary_demo.png)

### Lightweight Single-Turn AI Analyst & Quality / Safety Overview
![AI Analyst Overview](assets/screenshots/phase_7_7_1_final_dashboard/09_ai_analyst_overview.png)
![Quality and Safety Overview](assets/screenshots/phase_7_7_1_final_dashboard/12_quality_and_safety_overview.png)

---

## 10. How to Run (Tiered Reproducibility)

Because raw review data, model weights, and local Chroma binaries are intentionally excluded from this public repository, reproducibility is organized into **5 clear levels**.

### Prerequisites
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Level A — Repository Inspection & Clean-Clone Unit Tests *(Works Immediately)*
Inspect code, sanitized metrics (`models/public_model_metrics.json`), evaluation reports, and 18 official screenshots immediately.

Run the **clean-clone unit test suite** (all **19 self-contained test modules / 195 unit tests pass with 0 failures** without raw data, weights, or vectorstore):
```bash
python -m unittest   tests.test_agent_tools   tests.test_ai_analyst_agent   tests.test_ai_analyst_agent_evaluation   tests.test_ai_analyst_tab   tests.test_binary_sentiment_experiment   tests.test_data_preprocessing   tests.test_evaluate_models   tests.test_evaluate_retrieval   tests.test_finetune_distilbert   tests.test_llm_api_mode   tests.test_llm_summarizer   tests.test_rag_engine   tests.test_rag_pipeline   tests.test_real_api_summary_examples   tests.test_streamlit_app   tests.test_tool_router   tests.test_tool_router_evaluation   tests.test_topic_clustering   tests.test_train_embedding_model -v
```

Run the **lightweight single-turn AI Analyst CLI demo** (no vectorstore or API key required):
```bash
python tools/run_ai_analyst_agent_demo.py
```

> **Note on Asset-Dependent Tests**: Two additional test modules (`tests.test_dashboard_data` — 6 of 14 cases; `tests.test_summary_quality_evaluation` — 1 of 12 cases) intentionally assert against locally generated review-level / raw-evidence files (`data/processed/ola_reviews_labeled.csv`, `data/processed/topic_summary.csv`, `models/model_metrics.json`, `reports/rag_summary_examples.json`, `reports/real_api_summary_examples.json`) and are **not** hidden with `unittest.skip`. They pass in full (`python -m unittest discover -s tests -v`, 221 tests) once local assets are rebuilt in Level C.

### Level B — Lightweight Dashboard Boot *(Static / Fallback Sections)*
```bash
streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8601
# Or on Windows:
# run_app.bat
```
Without locally generated CSV/metrics/Chroma files, safe loaders (`src/dashboard_data.py`) keep the app bootable and display transparent warnings / fallback states rather than crashing.

### Level C — Local Vectorstore Rebuild & Live Retrieval / Mock RAG
> **Important**: `mock` mode replaces LLM summary generation only—it still executes real semantic retrieval against local Chroma.

1. Place a legitimately obtained `OlaCustomerReviews.csv` in `data/raw/OlaCustomerReviews.csv`.
2. Run preprocessing, topic clustering, and Chroma indexing locally:
   ```bash
   python src/data_preprocessing.py
   python src/topic_clustering.py
   python src/build_vectorstore.py
   ```
3. Launch the Dashboard (Level B) to use live **RAG Summary Demo (mock mode)** and **AI Analyst** retrieval/summary queries.

### Level D — Optional Real External API Mode
1. Copy `.env.example` to `.env` (`.env` is gitignored and never committed).
2. Fill in `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` for an OpenAI-compatible provider.
3. In the Streamlit **RAG Summary Demo** tab, select `api` mode and explicitly tick the external-API confirmation checkbox.

### Level E — Full Model Retraining
With `data/processed/ola_reviews_labeled.csv` generated from Level C:
```bash
python src/train_baseline_models.py
python src/train_embedding_model.py
python src/finetune_distilbert.py
python src/binary_sentiment_experiment.py
```

---

## 11. Repository Structure

```text
Ola-public/
├─ app/
│  └─ streamlit_app.py                  # 7-tab Streamlit workbench
├─ src/                                 # Core preprocessing, modeling, RAG, router & orchestrator modules
├─ tools/                               # CLI demos & fixed-query evaluators (Tool Router / AI Analyst)
├─ tests/                               # 21 product test modules (195 clean-clone tests + 2 asset-dependent suites)
├─ docs/                                # Historical / implemented Agent Orchestrator feasibility & interface docs
├─ reports/                             # Curated modeling, sanitized retrieval/RAG/guard & fixed eval reports
├─ data/processed/
│  ├─ preprocessing_summary.json        # Aggregate dataset statistics only
│  └─ retrieval_eval_queries.json       # Fixed 18-query retrieval evaluation spec
├─ models/
│  └─ public_model_metrics.json         # Sanitized aggregate metrics snapshot (0 paths, 0 review IDs)
├─ assets/
│  ├─ figures/                          # 14 official modeling & clustering figures
│  └─ screenshots/phase_7_7_1_final_dashboard/  # 18 verified Dashboard screenshots
├─ .env.example                         # Credential template (empty secret fields)
├─ .gitignore                           # Public safety ignore rules (secrets, raw data, weights, vectorstore)
├─ CHANGELOG.md                         # Simplified public milestone changelog
├─ LICENSE                              # MIT License
├─ requirements.txt                     # Pinned core dependencies (no LangChain / LangGraph)
├─ run_app.bat                          # Windows local Dashboard launcher (127.0.0.1:8601)
└─ README.md
```

---

## 12. Data / Model Asset Notice

To respect data privacy, dataset redistribution boundaries, and lightweight Git hygiene, this public repository **explicitly excludes**:
- Raw and review-level datasets (`data/raw/OlaCustomerReviews.csv`, `ola_reviews_labeled.csv`, `negative_reviews_with_topics.csv`, `topic_summary.csv` with representative review text, `embedding_split_metadata.json`, and `*.npy` review embeddings).
- Large binary model artifacts and vector indexes (`models/distilbert/` ~269 MB, `*.pkl` serialized models, `vectorstore/chroma/`, `.cache/`).
- Raw-evidence retrieval/RAG/API logs containing review texts or row-level UUID `review_id`s.
- Local `.env` credentials and internal development governance logs.

All published numbers are backed by reproducible code, sanitized aggregate artifacts (`models/public_model_metrics.json`, `data/processed/preprocessing_summary.json`), curated reports in `reports/`, and 18 visually verified Dashboard screenshots.

---

## 13. Honest Capability Boundary & Limitations

- **Not a Production or Cloud-Deployed System**: Designed as a local, inspectable engineering portfolio and interview workbench.
- **Not a Full Autonomous Agent**: The AI Analyst (`src/ai_analyst_agent.py`) is a **lightweight single-turn orchestrator** (`is_full_agent=False`) with **no multi-turn memory, no planner, no autonomous execution loop, and no LangChain / LangGraph runtime**.
- **Rule-Based Routing**: `src/tool_router.py` uses deterministic bilingual keyword/context rules rather than LLM semantic routing; fixed 48-query / 32-query scores of `1.0000` prove rule consistency on the defined suite, not open-domain generalization.
- **Mock-First & Explicit API Opt-In**: Default mode is `mock` (`external_api_called=False`). Real API validation via DeepSeek covers **3 fixed queries** as a smoke check, not a comprehensive RAG benchmark.
- **Evaluation Scope**: Retrieval evaluation (`Phase 5.5`) is **weakly supervised** (not a human gold IR benchmark), and Summary Quality Guard (`Phase 6.6`) is a **lightweight rule-based guard** (not a full semantic hallucination evaluation).
- **Dataset Licensing**: Redistribution license for the original third-party Play Store reviews dataset is unverified; therefore no raw or review-level data is redistributed here.

---

## License

Code and documentation authored in this repository are licensed under the [MIT License](LICENSE).
