<p align="right"><a href="README.md">English</a> | <strong>简体中文</strong></p>

# Ola 网约车用户体验智能分析平台

> **端到端 Agentic RAG 与 NLP 工程平台：Hybrid 混合检索与 Cross-Encoder 精排 · LangGraph 有状态多步 Agent · 30 场景 E2E 自动化评估与 JSONL Trace 可观测性 · FastAPI SSE + Docker**  
> End-to-End Agentic RAG & NLP Engineering Platform built for AI Application & LLM Engineering.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#10-运行与分层复现指南tiered-reproducibility)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)](#6-langgraph-有状态多步-agent-与自修正防幻觉闭环)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)](#8-fastapi--sse-流式服务docker-容器化与双工作台)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](#level-c--一键-docker-compose-容器化启动)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Clean-Clone Tests](https://img.shields.io/badge/Clean--Clone%20Tests-219%20Passed%20(23%2F25%20Modules)-brightgreen)](#level-a--clean-clone-单元测试与命令行演示立即可跑)

---

## 1. 项目概览与架构演进

本项目基于 **3,578 条清洗后的 Ola Play Store 真实英文用户评论**（`negative = 1,888`、`neutral = 160`、`positive = 1,530`；评分映射 `1–2 -> negative`、`3 -> neutral`、`4–5 -> positive`），围绕 **AI 应用开发 / 大模型应用开发** 工程实践，完成了从 **Baseline（传统 NLP + 单路 RAG + 单轮规则路由）** 到 **Upgraded AI 工程平台（混合精排 + LangGraph 有状态多步自修正 Agent + 30 场景 E2E 评估与 Trace 可观测性 + FastAPI SSE 服务化）** 的完整两代演进。

| 工程层级 | Baseline 架构（`v1.0`） | 升级后 AI 工程平台（`v2.0`） | 量化验证收益 |
|---|---|---|---|
| **检索层（Retrieval）** | 单路 Dense 语义检索（`all-MiniLM-L6-v2` + Chroma） | **Okapi BM25 + Dense RRF 混合召回 + `ms-marco-MiniLM-L-6-v2` Cross-Encoder 精排 + 保守情感 Metadata Filter**（`src/hybrid_retriever.py`、`src/reranker.py`） | 36 查询消融：`P@3: 0.8611 -> 1.0000`、`NDCG@5: 0.9086 -> 1.0000`、**Top-1 极性反转率 `16.67% -> 0.00%`**；首批 3 查询人工 Gold Qrels 子集：`NDCG@5: 0.3946 -> 0.6284`、`MRR: 0.3333 -> 0.6667` |
| **Agent 编排层** | 确定性单轮规则路由与模板编排（`src/tool_router.py`、`src/ai_analyst_agent.py`） | **LangGraph 6 节点有状态多步 Agent**（`src/langgraph_analyst.py`）：单轮多工具协同对比、`MemorySaver` 多轮记忆、原生 OpenAI-compatible Function Calling、Pydantic v2 强契约、**`grounding_guard -> revise_answer` 防幻觉自修正回环（`max_retries=2`）** | 单轮执行多维度工具组合（如 3 工具联合对比司机取消 vs 支付退款）；幻觉注入自修正恢复率 `2/2 = 1.0000`，28 条正常用例 `0` 误报 |
| **评估与可观测性** | 18 查询弱监督评估 + 7 例规则质量护栏 | **30 场景 6 大类端到端自动化评估**（`src/evaluate_agent_e2e.py`）+ **线程安全 JSONL 全链路 TraceLogger**（`src/observability.py`）+ 可选 RAGAS 风格 `LLMJudgeScore` | `overall_pass_rate = 1.0000`（30/30）、多步/多轮/拒答/自修正均 `1.0000`；`P50 = 263.44 ms / P95 = 517.13 ms`、`sensitive_leakage = 0` |
| **服务化与交互展示** | 单体本地 Streamlit 分析看板（`app/streamlit_app.py`） | **独立 FastAPI（`2.0.0`）+ 真实 LangGraph SSE 流式推送（`POST /api/v1/chat/stream`）+ Docker Compose + 4 页签 AI Engineering Workbench**（`api/main.py`、`app/streamlit_v2_workbench.py`） | 节点级实时流式进度与答案输出、API 离线自动降级本地执行；冻结版经典分析看板零破坏（**219 项 Clean-Clone 单测全通过**） |

---

## 2. 系统总体架构

```mermaid
flowchart TD
    A["原始评论 CSV（仅本地留存）"] --> B["防泄漏数据清洗与三分类标签 (src/data_preprocessing.py)"]
    B --> C1["多范式情感建模：TF-IDF / MiniLM+LR / DistilBERT 真微调"]
    B --> C2["负面评论主题聚类：MiniLM + KMeans (k=7)"]
    C2 --> D["Chroma 双集合向量库 (ola_all_reviews / ola_negative_reviews)"]

    D --> E["混合检索与精排引擎 (src/hybrid_retriever.py + src/reranker.py)<br/>BM25 + Dense RRF -> Cross-Encoder Rerank -> Metadata Filter"]
    C1 --> F
    C2 --> F
    E --> F["LangGraph 6 节点有状态多步 Agent (src/langgraph_analyst.py)<br/>plan_and_select_tools -> execute_tools -> synthesize_answer -> grounding_guard"]
    F -- "引用造假 / 无证据夸大 (retries < 2)" --> F2["revise_answer（条件边自修正回环）"]
    F2 --> F
    F -- "护栏通过" --> G["finalize_response + MemorySaver 多轮状态记忆"]

    G --> H["JSONL 全链路 Trace 可观测性与 30 场景 E2E 评估<br/>(src/observability.py, src/evaluate_agent_e2e.py)"]
    E --> I["FastAPI + 真实 SSE 流式后端服务 (api/main.py :8000)"]
    G --> I
    H --> I

    I --> J1["AI Engineering Workbench (app/streamlit_v2_workbench.py :8602)"]
    C1 --> J2["Classic Analytics Dashboard (app/streamlit_app.py :8601)"]
    E --> J2
```

---

## 3. 界面展示（真实联调高清截图）

### A. AI Engineering Workbench（`app/streamlit_v2_workbench.py` + 实时 FastAPI SSE）
以下 5 张 `1440×900` 高清截图均采集自真实运行的 AI 工程工作台，直连本地 FastAPI + SSE 后端（`http://127.0.0.1:8000`，默认安全模式 `deterministic_mock`，`external_api_called=False`）。

#### 1）混合检索四策略消融总览与实时检索实验室（热缓存 CPU 耗时 `123.87 ms`）
![Retrieval Ablation Overview](assets/screenshots/ai_engineering_workbench/01_retrieval_ablation_overview.png)
![Retrieval Live Playground](assets/screenshots/ai_engineering_workbench/02_retrieval_live_playground.png)

#### 2）LangGraph 有状态多步 Agent（FastAPI SSE 实时节点流 + 3 工具联合调用链路）
![LangGraph Multi-Step Agent](assets/screenshots/ai_engineering_workbench/03_langgraph_multi_step_agent.png)

#### 3）30 场景 E2E 评估、全链路 JSONL Trace 检查器与 FastAPI / Docker 服务契约
![E2E Evaluation and Trace Inspector](assets/screenshots/ai_engineering_workbench/04_e2e_eval_and_trace_inspector.png)
![API Service and Docker](assets/screenshots/ai_engineering_workbench/05_api_service_and_docker.png)

### B. Classic Analytics Dashboard（`app/streamlit_app.py` — 完整 18 张分析看板截图）
原有 7 页签经典数据分析与建模看板完整保留且零回归，完整 23 张截图画廊见 [`assets/screenshots/README.md`](assets/screenshots/README.md)。

![Project Overview](assets/screenshots/phase_7_7_1_final_dashboard/01_project_overview.png)
![Model Performance](assets/screenshots/phase_7_7_1_final_dashboard/03_model_performance.png)

---

## 4. 多范式情感建模与负面主题聚类

全部实验统一采用 `random_state = 42` 的 80/20 分层切分，所有向量化器严格**仅在训练集 fit** 防止数据泄漏（脱敏聚合快照见 [`models/public_model_metrics.json`](models/public_model_metrics.json)）。

| 范式 | 模型 | Accuracy | Macro F1 | Weighted F1 | Neutral Recall | 方法与边界说明 |
|---|---|---:|---:|---:|---:|---|
| TF-IDF 基线 | Logistic Regression (`balanced`) | 0.8310 | 0.6068 | 0.8346 | 0.0938 | `ngram=(1,2)`，`max_features=20000` |
| TF-IDF 基线 | Linear SVM (`balanced`) | 0.8492 | 0.5980 | 0.8400 | 0.0312 | 高 Accuracy 掩盖 neutral 召回极低 |
| TF-IDF 基线 | Random Forest (`balanced`) | 0.8450 | **0.6073** | 0.8370 | 0.0625 | TF-IDF 阶段 Macro F1 最优 |
| Embedding + 线性分类 | MiniLM (`all-MiniLM-L6-v2`) + LR | 0.8198 | **0.6163** | 0.8422 | 0.1562 | **语义向量特征分类（非微调）** |
| Transformer 真微调 | **DistilBERT (`distilbert-base-uncased`)** | **0.8547** | **0.6485** | **0.8609** | **0.1875** | **自定义 PyTorch 训练循环**（`AdamW`、加权 `CrossEntropyLoss`、CPU 2 epochs；*未使用* `transformers.Trainer`） |
| 二分类对照 *（剔除 neutral）* | TF-IDF + Logistic Regression | 0.9225 | **0.9215** | 0.9225 | N/A | 印证 `rating=3` 样本稀缺且语义模糊是三分类核心上限 |

- **负面主题聚类**：对 1,888 条负面评论 MiniLM 向量执行 KMeans（`k ∈ [4, 8]`，`random_state = 42`），按 Silhouette 最优选择 **`k = 7`**（`0.1201`），识别出司机取消订单、服务与退款、App 登录故障与混合语言噪声等主题。
- 详细中文报告：[`model_evaluation_report_zh.md`](reports/model_evaluation_report_zh.md)、[`embedding_model_report_zh.md`](reports/embedding_model_report_zh.md)、[`distilbert_finetuning_report_zh.md`](reports/distilbert_finetuning_report_zh.md)、[`binary_sentiment_report_zh.md`](reports/binary_sentiment_report_zh.md)、[`topic_clustering_report_zh.md`](reports/topic_clustering_report_zh.md)。

---

## 5. 混合检索、Cross-Encoder 精排与消融实验

单路 Dense 语义检索在实战中暴露出两类典型 Bad Case：**正向查询极性反转**（例如查询 `"good smooth ride experience"` 反而召回含 `"ride"`/`"experience"` 的 1 星差评排在 Top-1）以及**精确词面/技术词汇漏召回**（如 `otp`、`2000`、`wallet`）。

为此在 [`src/hybrid_retriever.py`](src/hybrid_retriever.py) 与 [`src/reranker.py`](src/reranker.py) 中构建四阶段可消融检索链路：
1. **零新增依赖 Okapi BM25 索引**：显式保留否定词（`not`、`no`、`unable`）与数字/业务关键词；
2. **加权 Reciprocal Rank Fusion（RRF）**：融合 Chroma 稠密向量与 BM25 稀疏检索候选（`candidate_k = 20`）；
3. **Cross-Encoder 精排**：使用 `cross-encoder/ms-marco-MiniLM-L-6-v2` 交互式打分重排，离线本地缓存优先并在模型缺失时自动安全降级；
4. **保守型 Query 元数据过滤**：仅当查询呈现明确单一情感极性时注入 `sentiment_label` 过滤，混合/中性查询自动跳过，候选不足自动回退无过滤召回。

### 36 查询 × 4 策略受控消融对比（`ola_all_reviews`，结构化弱监督口径）

| 策略 | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 极性反转率 | CPU 延迟 P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` *（Baseline）* | 0.8611 | 0.8722 | 0.9120 | 0.9086 | 0.8722 | 16.67% | 17.80 / 21.12 |
| `hybrid` *（BM25 + Dense RRF）* | 0.8796 | 0.8667 | 0.9074 | 0.9095 | 0.8667 | 16.67% | 20.63 / 28.99 |
| `hybrid_rerank` *（+ Cross-Encoder）* | 0.9259 | 0.9278 | 0.9514 | 0.9503 | 0.9278 | 8.33% | 116.82 / 179.92 |
| **`hybrid_rerank_filter`** *（完整方案）* | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.00%** | 210.13 / 279.73 |

- **首批人工 Gold Qrels 验证子集（3 条查询 / 19 条人工分级样本，TREC `unjudged=0` 规范）**：真实人工相关性排序增益一致——`dense`（`P@3 = 0.2222`、`MRR = 0.3333`、`NDCG@5 = 0.3946`）→ `hybrid_rerank`（`P@3 = 0.4444`、`MRR = 0.6667`、`NDCG@5 = 0.6284`）。
- 报告链接：[`retrieval_ablation_v2_report_zh.md`](reports/retrieval_ablation_v2_report_zh.md)、[`retrieval_gold_eval_v2_report_zh.md`](reports/retrieval_gold_eval_v2_report_zh.md)、[`retrieval_ablation_v2_results.json`](reports/retrieval_ablation_v2_results.json)。

---

## 6. LangGraph 有状态多步 Agent 与自修正防幻觉闭环

实现于 [`src/langgraph_analyst.py`](src/langgraph_analyst.py)（同时完整保留基线单轮 [`src/tool_router.py`](src/tool_router.py) 与 [`src/ai_analyst_agent.py`](src/ai_analyst_agent.py) 供架构对照）：

- **显式 6 节点 `StateGraph`**：`plan_and_select_tools` → `execute_tools` → `synthesize_answer` → `grounding_guard` → *（护栏未通过时条件边回环，`max_retries=2`）* `revise_answer` → `finalize_response`。
- **单轮多工具复合对比**：面对跨维度问题（如「对比司机取消订单和支付退款两类投诉的占比与典型证据，并给出改进优先级」），单轮协同调用 `get_negative_topics` + 多路 `search_reviews_v2` 并去重聚合真实证据。
- **多轮记忆（`MemorySaver`）**：基于 `thread_id` 持久化会话状态，自动消解“刚才提到的退款问题里……”等指代追问。
- **原生 Tool Calling 与安全契约**：内置标准 OpenAI-compatible `OPENAI_TOOL_SCHEMAS`、Pydantic v2 结构化校验（`StructuredAnalystDraft` / `GroundingGuardVerdict`）、默认离线 `deterministic_mock`（`allow_external_api=False`）与凭据自动脱敏（`[REDACTED]`）。

---

## 7. 30 场景端到端自动化评估与全链路 Trace 可观测性

实现于 [`src/observability.py`](src/observability.py) 与 [`src/evaluate_agent_e2e.py`](src/evaluate_agent_e2e.py)，基于固定中英文 30 场景评估集 [`data/processed/agent_e2e_eval_queries_v2.json`](data/processed/agent_e2e_eval_queries_v2.json)：

| 评测类别 | 用例数 | 总通过率 | 工具选择准确率 | 引用合法率 | 护栏忠实率 | 平均工具调用数 |
|---|---:|---:|---:|---:|---:|---:|
| `single_aspect_rag`（单维 RAG） | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| `multi_tool_compound`（多工具复合对比） | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.17 |
| `multi_turn_memory`（多轮记忆追问） | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.88 |
| `analytics_governance`（系统治理分析） | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| `self_correction_fault_injection`（幻觉注入自修正） | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.00 |
| `out_of_scope_refusal`（越界与空查询拒答） | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 |
| **总计（30 场景）** | **30** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.60** |

- **可观测性汇总**：`latency_p50_ms = 263.44 ms`、`latency_p95_ms = 517.13 ms`、`self_correction_recovery_rate = 1.0000`（2/2 幻觉注入用例触发自修正并修复，28 条正常用例零误报）、`external_api_called_count = 0`、`sensitive_leakage_count = 0`。
- **可选 LLM-as-a-Judge**：支持 `--enable-llm-judge --allow-external-api` 开启 RAGAS 风格 3 维语义打分（`faithfulness` / `answer_relevance` / `context_utilization`），未启用时诚实记录 `llm_judge_executed = False`、绝不编造分数。
- 详细报告：[`reports/agent_e2e_eval_v2_report_zh.md`](reports/agent_e2e_eval_v2_report_zh.md)、[`reports/agent_e2e_eval_v2_results.json`](reports/agent_e2e_eval_v2_results.json)。

---

## 8. FastAPI + SSE 流式服务、Docker 容器化与双工作台

实现于 [`api/main.py`](api/main.py)、[`Dockerfile`](Dockerfile)、[`docker-compose.yml`](docker-compose.yml) 与 [`app/streamlit_v2_workbench.py`](app/streamlit_v2_workbench.py)：

| Method | Endpoint | 功能说明 |
|---|---|---|
| `GET` | `/health` | 服务健康状态（`version: 2.0.0`）、向量库就绪度与实时 Trace 计数 |
| `POST` | `/api/v1/retrieve` | 4 策略混合检索服务与分阶段毫秒耗时 |
| `POST` | `/api/v1/chat` | LangGraph 有状态多步 Agent 同步 JSON 接口（自动写入 Trace） |
| `POST` | `/api/v1/chat/stream` | 基于 `StateGraph.stream(stream_mode="updates")` 的真实 **SSE** 流式端点（实时推送 `trace_start`、`node_update`、`answer_chunk`、`final`、`done`） |
| `GET` | `/api/v1/analytics/overview` | 情感分布、Macro F1 对比与负面主题摘要 |
| `GET` | `/api/v1/eval/summary` | 检索消融与 30 场景 E2E 评估聚合指标（兼容 `/api/v1/eval/v2-summary`） |
| `GET` | `/api/v1/traces/summary` | JSONL Trace 聚合查询（支持 `live` / `eval` / `all` 过滤） |

---

## 9. 精选公开评估报告一览

| 评估产出 | 评估范围 | 报告链接 |
|---|---|---|
| 36 查询混合检索消融实验 | `ola_all_reviews` 4 策略对比（弱监督口径） | [`reports/retrieval_ablation_v2_report_zh.md`](reports/retrieval_ablation_v2_report_zh.md) |
| 首批人工 Gold Qrels 评估 | 3 查询 / 19 人工分级样本（TREC `unjudged=0`） | [`reports/retrieval_gold_eval_v2_report_zh.md`](reports/retrieval_gold_eval_v2_report_zh.md) |
| 30 场景 Agent 端到端评估与可观测性 | 6 大类测试 + JSONL Trace 统计 | [`reports/agent_e2e_eval_v2_report_zh.md`](reports/agent_e2e_eval_v2_report_zh.md) |
| 真实外部 API 冒烟验证 | DeepSeek 3 条固定查询（`deepseek-v4-pro`） | [`reports/real_api_summary_validation_summary_zh.md`](reports/real_api_summary_validation_summary_zh.md) |
| 基线护栏与单轮 Router / Orchestrator 评估 | 48 查询 Router + 32 查询单轮编排器 | [`reports/summary_quality_evaluation_report_zh.md`](reports/summary_quality_evaluation_report_zh.md)、[`reports/tool_router_eval_summary.md`](reports/tool_router_eval_summary.md)、[`reports/ai_analyst_agent_eval_summary.md`](reports/ai_analyst_agent_eval_summary.md) |

---

## 10. 运行与分层复现指南（Tiered Reproducibility）

由于原始第三方评论 CSV、模型权重与本地 Chroma 二进制索引未上传公开仓，项目提供清晰的五层复现路径：

### 环境准备
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Level A — Clean-Clone 单元测试与命令行演示（立即可跑）
无需原始数据、向量库或 API Key，直接运行全部 **23 个自包含测试模块（共 219 项测试全通过，0 失败）**：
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

运行基线单轮 AI Analyst 命令行演示：
```bash
python tools/run_ai_analyst_agent_demo.py
```

> **资产依赖测试说明**：另外 2 个模块（`tests.test_dashboard_data` 中 6/14 用例、`tests.test_summary_quality_evaluation` 中 1/12 用例）显式校验本地生成的评论级 CSV 与原始证据 JSON，未用 `unittest.skip` 掩盖依赖；在 Level D 重建本地数据后即可全量通过。

### Level B — 启动 FastAPI + AI Engineering Workbench 本地联调
```bash
# 终端 1：启动 FastAPI + SSE 后端（Swagger 文档位于 http://127.0.0.1:8000/docs）
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 终端 2：启动 AI Engineering Workbench（http://127.0.0.1:8602）
streamlit run app/streamlit_v2_workbench.py --server.address=127.0.0.1 --server.port=8602

# 可选：启动 Classic Analytics Dashboard（http://127.0.0.1:8601）
streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8601
# Windows 快捷启动脚本：run_v2_stack.bat  /  run_app.bat
```

### Level C — 一键 Docker Compose 容器化启动
```bash
docker compose up --build
# FastAPI Swagger 文档：      http://127.0.0.1:8000/docs
# AI Engineering Workbench：  http://127.0.0.1:8602
```

### Level D — 本地重建向量库并运行完整 LangGraph 与 30 场景 E2E 评估
1. 将合法获取的 `OlaCustomerReviews.csv` 放入 `data/raw/OlaCustomerReviews.csv`。
2. 依次构建清洗数据、主题聚类与 Chroma 向量库：
   ```bash
   python src/data_preprocessing.py
   python src/topic_clustering.py
   python src/build_vectorstore.py
   ```
3. 运行 LangGraph 多步演示与 30 场景 E2E 评估：
   ```bash
   python tools/run_langgraph_analyst_demo.py
   python tools/evaluate_agent_e2e.py
   ```

### Level E — 可选外部 OpenAI-Compatible API 模式与全量重训
1. 复制 `.env.example` 为 `.env`（已被 `.gitignore` 忽略），填入 `LLM_PROVIDER`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`。
2. 在前端显式勾选 `allow_external_api` 或通过 `--enable-llm-judge --allow-external-api` 启用真实外部 API。
3. 可按需运行 `src/train_baseline_models.py`、`src/train_embedding_model.py`、`src/finetune_distilbert.py`、`src/binary_sentiment_experiment.py` 复现全部模型指标。

---

## 11. 仓库目录结构

```text
ola-review-ai-platform/
├─ api/
│  └─ main.py                           # FastAPI + 真实 LangGraph SSE 流式后端 (:8000)
├─ app/
│  ├─ streamlit_v2_workbench.py         # 4 页签 AI Engineering Workbench (:8602)
│  └─ streamlit_app.py                  # 7 页签 Classic Analytics Dashboard (:8601，视觉冻结)
├─ src/                                 # 情感建模、混合精排检索、LangGraph Agent、Trace 与 E2E 评估核心源码
├─ tools/                               # CLI 演示、Gold Qrels 评估器与 30 场景 E2E 运行入口
├─ tests/                               # 25 个测试模块（23 个 clean-clone 模块 = 219 项单测 + 2 个资产依赖套件）
├─ docs/                                # Agent Orchestrator 演进可行性评审与接口设计文档
├─ reports/                             # 建模、混合检索消融、人工 Gold 子集、E2E 评估与护栏报告
├─ data/processed/                      # 纯聚合统计与 18/36/30 固定评估查询集（无原始评论）
├─ models/public_model_metrics.json     # 脱敏建模聚合指标（0 绝对路径、0 review_id）
├─ assets/
│  ├─ figures/                          # 14 张建模与聚类图表
│  └─ screenshots/
│     ├─ ai_engineering_workbench/      # 5 张 AI Engineering Workbench 实时联调截图
│     └─ phase_7_7_1_final_dashboard/   # 18 张 Classic Analytics Dashboard 正式截图
├─ Dockerfile / docker-compose.yml / .dockerignore
├─ run_v2_stack.bat / run_app.bat
├─ .env.example / .gitignore / CHANGELOG.md / LICENSE / requirements.txt
└─ README.md / README_ZH.md
```

---

## 12. 数据安全边界与诚实局限

- **零原始数据与密钥泄露**：原始评论 CSV（`data/raw/`）、行级清洗/主题 CSV、`retrieval_gold_annotation_pool_v2.csv`、`retrieval_gold_qrels_v2.json`、`.npy` 向量、`models/distilbert/`、`vectorstore/chroma/`、`logs/*.jsonl` 与 `.env` 均严格排除并由 `.gitignore` 保护。
- **本地工程作品集定位（非生产云服务）**：提供 Docker Compose 本地一键可复现前后端编排，不含多租户鉴权、云端密钥托管或分布式告警集群。
- **透明评估口径**：
  - 36 查询消融基于结构化弱监督标准；人工相关性排序增益已在首批 3 查询 / 19 样本 TREC Gold Qrels 子集上完成验证（可通过 `tools/evaluate_gold_qrels.py` 扩展至全量 338 对样本）。
  - 30 场景 E2E 评估默认在 `deterministic_mock`（`external_api_called=0`）下确定性验证多工具编排、多轮记忆、引用校验与故障注入自修正闭环；LLM-as-a-Judge 需用户显式开启，关闭时绝不伪造打分。
  - DeepSeek 真实外部 API 验证覆盖 3 条固定冒烟查询。

---

## 开源协议

本仓库原创代码与文档采用 [MIT License](LICENSE) 开源。
