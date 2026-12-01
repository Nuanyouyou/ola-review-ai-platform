# Official Dashboard Screenshots (`phase_7_7_1_final_dashboard`)

All **18 screenshots** below were captured directly from the local Streamlit workbench (`app/streamlit_app.py`, `127.0.0.1:8601`) with real local assets loaded and default safe mock mode enabled (`external_api_called=False`).

## Core Tab & Detail Views (16 Images)

| File | Tab / Section | What It Shows |
|---|---|---|
| `01_project_overview.png` | Project Overview | Dataset metrics (3,578 reviews), sentiment split, capability boundaries |
| `02_project_roadmap.png` | Project Overview | End-to-end engineering roadmap timeline |
| `03_model_performance.png` | Model Performance | TF-IDF, MiniLM embedding, DistilBERT fine-tuning & binary control Macro F1 table |
| `04_negative_topics_overview.png` | Negative Topics | KMeans (`k=7`) negative topic share distribution and keywords |
| `05_retrieval_evaluation_overview.png` | Retrieval Evaluation | Collection-scoped weakly supervised retrieval metrics |
| `06_retrieval_risk_cases_and_metrics.png` | Retrieval Evaluation | Success & low-score risk query analysis |
| `07_rag_summary_demo.png` | RAG Summary Demo | Grounded summary controls, default mock mode & explicit API guard |
| `08_rag_retrieved_evidence.png` | RAG Summary Demo | Evidence Inspector — Retrieved Evidence two-column card grid |
| `09_ai_analyst_overview.png` | AI Analyst | Single-turn AI Analyst workbench, metadata labels & grounded Answer |
| `10a_ai_analyst_evidence.png` | AI Analyst | Detail Inspector — Evidence tab (structured two-column cards) |
| `10b_ai_analyst_metrics.png` | AI Analyst | Detail Inspector — Metrics tab (Collection text card, KPI grid & JSON expander) |
| `11a_ai_analyst_warnings_and_limitations.png` | AI Analyst | Detail Inspector — Warnings & Limitations two-column transparency view |
| `11b_ai_analyst_source_trace.png` | AI Analyst | Detail Inspector — Source Trace tab (router, tool & source files) |
| `11c_ai_analyst_raw_output.png` | AI Analyst | Detail Inspector — Raw Output audit JSON tab *(audit reference)* |
| `12_quality_and_safety_overview.png` | Quality & Safety | Summary Quality Guard metrics & grounding boundaries |
| `13_real_api_validation_examples.png` | Quality & Safety | Historical DeepSeek 3-query real API smoke validation overview |

## Supplementary Views (2 Images)

| File | Tab / Section | What It Shows |
|---|---|---|
| `A1_negative_topics_topic_cards.png` | Negative Topics | Per-topic summary cards and normalized mixed-language cluster label |
| `A2_rag_evidence_used.png` | RAG Summary Demo | Evidence Inspector — Evidence Used tab (independent from Retrieved Evidence) |
