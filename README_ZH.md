<p align="right"><a href="README.md">English</a> | <strong>简体中文</strong></p>

# Ola 网约车用户体验智能分析平台

> **端到端 NLP 情感建模 + 证据受限 RAG + 可解释单轮 AI Analyst 工作台**  
> End-to-End NLP + Grounded RAG + Explainable Single-Turn AI Analyst Workbench

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#10-运行与分层复现指南tiered-reproducibility)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?logo=streamlit&logoColor=white)](#9-dashboard-界面展示)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Clean-Clone Tests](https://img.shields.io/badge/Clean--Clone%20Tests-195%20Passed%20(19%2F21%20Modules)-brightgreen)](#level-a--仓库审阅与-clean-clone-单元测试立即可跑)

---

## 1. 项目概览

本项目在早期研究生课程小组项目基础上重构升级，面向 **AI 应用开发 / 大模型应用开发** 工程实践，围绕 **Ola Play Store 真实用户评论**构建了一套可复现、可解释、边界清晰的端到端智能分析系统。项目不盲目堆砌流行框架，而是优先把 **防数据泄漏建模、证据绑定 RAG、确定性安全护栏、透明评估口径与分层可复现工程规范** 做扎实。

- **数据规模**：3,578 条清洗后的英文用户评论（`negative = 1,888`、`neutral = 160`、`positive = 1,530`；评分映射规则：`1–2 -> negative`、`3 -> neutral`、`4–5 -> positive`）。
- **核心能力**：
  - 多范式情感分类对照（**TF-IDF 传统基线**、**MiniLM Embedding + 逻辑回归**、**DistilBERT 自定义 PyTorch 真微调**，以及 **negative vs. positive 二分类对照实验**）。
  - 无监督负面评论主题聚类（**MiniLM Embedding + KMeans `k=7`**）。
  - 本地双集合向量检索（**Chroma** + `all-MiniLM-L6-v2`）与 **弱监督检索质量评估**。
  - **证据受限 RAG 总结层**（默认安全 `mock` 模式 + 可选 OpenAI-compatible API 模式，含严格 JSON 解析、引用 ID 校验、失败自动降级与 UI 显式确认开关）。
  - **确定性规则 Tool Router** + **轻量级单轮 AI Analyst Orchestrator**（统一输出 schema：`answer`、`evidence`、`metrics`、`warnings`、`limitations`、`source_trace`）。
  - **7 页签本地 Streamlit 工作台**（`app/streamlit_app.py`），已完成人工视觉冻结并附 18 张正式截图。

---

## 2. 核心量化结果

以下所有指标均来自本地真实实验运行（脱敏聚合快照见 [`models/public_model_metrics.json`](models/public_model_metrics.json)）：

| 子系统 | 评估范围 | 已验证核心指标 | 诚实边界说明 |
|---|---|---|---|
| **三分类情感建模** | 80/20 分层切分（`n=3,578`，`seed=42`） | **DistilBERT 真微调 Macro F1 = `0.6485`**（`Acc = 0.8547`，`Weighted F1 = 0.8609`）> MiniLM+LR `0.6163` > TF-IDF RF `0.6073` | `neutral` 类样本稀缺（仅 160 条，测试集 32 条）且语义模糊，故以 Macro F1 为首选指标而非 Accuracy |
| **二分类对照实验** | `negative` vs. `positive`（`n=3,418`，剔除 `neutral`） | **TF-IDF + LR Macro F1 = `0.9215`**（`Acc = 0.9225`） | 用于验证 `neutral` 模糊性是三分类主要瓶颈，不可替代三分类结果 |
| **负面主题聚类** | 1,888 条负面评论 KMeans（`k ∈ [4, 8]`） | 最佳 **`k = 7`**，`Silhouette = 0.1201`（覆盖司机取消、服务/退款、App 登录、混合语言噪声等簇） | 探索性无监督聚类，不等同于人工标注的 Gold 业务标签体系 |
| **Chroma 向量检索** | 18 条固定查询（`ola_all_reviews` / `ola_negative_reviews`） | `ola_all_reviews`：`P@3 = 0.8889`、`P@5 = 0.9333`、`Hit@5 = 1.0000`、`MRR = 0.9630`；负面库适用子集（15 条）：`1.0000` | 基于情感/关键词/主题 metadata 的**弱监督评估**，不是人工标注 Gold IR Benchmark |
| **Summary 质量护栏** | 7 条本地 mock + fake-API 示例 | `citation_validity = 1.0000`、`schema_consistency = 1.0000`、`unsupported_claim = 0.0000`、`mixed_evidence_warning_coverage = 0.7500` | 轻量级规则工程护栏，不是完整幻觉评测基准 |
| **真实 API 冒烟验证** | DeepSeek 3 条固定查询（`deepseek-v4-pro`，`temp=0.0`） | `citation_validity = 1.0000`、`schema_consistency = 1.0000`、`unsupported_claim = 0.0000`、`mixed_evidence_warning_coverage = 1.0000` *（Prompt 修订后）* | **仅为 3 条小样例冒烟验证**，不是大规模人工评测或开放域 RAG Benchmark |
| **Tool Router 评估** | 48 条固定中英文查询（24 中 / 24 英，8 类 intent） | `intent_accuracy = 1.0000`、`selected_tool_accuracy = 1.0000`、`unknown_fallback = 1.0000`、`external_api_called = 0` | 针对确定性规则路由的固定集回归评估，非开放域语义路由 |
| **AI Analyst 评估** | 32 条固定中英文查询（16 中 / 16 英，8 类 intent） | `schema_validity = 1.0000`、`intent_accuracy = 1.0000`、`answer_non_empty = 1.0000`、`sensitive_leakage = 0`、`is_full_agent_true = 0` | 单轮确定性回答编排；校验结构与溯源边界，非开放域语义评测 |

---

## 3. 系统架构与数据流

```mermaid
flowchart TD
    A["原始评论 CSV（仅本地留存）"] --> B["数据清洗与三分类标签映射 (src/data_preprocessing.py)"]
    B --> C1["三分类与二分类情感模型 (TF-IDF / MiniLM+LR / DistilBERT)"]
    B --> C2["负面评论主题聚类 (MiniLM + KMeans k=7)"]
    C2 --> D["Chroma 双集合向量库 (ola_all_reviews / ola_negative_reviews)"]
    D --> E["语义检索与弱监督评估 (src/rag_engine.py, src/evaluate_retrieval.py)"]
    E --> F["证据受限 RAG 总结与质量护栏 (src/llm_summarizer.py, src/rag_pipeline.py)"]
    F --> G["确定性 Tool Router 与本地工具集 (src/tool_router.py, src/agent_tools.py)"]
    C1 --> G
    C2 --> G
    G --> H["轻量级单轮 AI Analyst Orchestrator (src/ai_analyst_agent.py)"]
    H --> I["7 页签本地 Streamlit 工作台 (app/streamlit_app.py)"]
    F --> I
```

---

## 4. 情感建模与实验对照

全部实验统一采用 `random_state = 42` 的 80/20 分层切分，所有向量化器严格**仅在训练集 fit**，彻底杜绝数据泄漏。

| 范式 | 模型 | Accuracy | Macro F1 | Weighted F1 | Neutral Recall | 方法与边界说明 |
|---|---|---:|---:|---:|---:|---|
| TF-IDF 基线 | Logistic Regression (`balanced`) | 0.8310 | 0.6068 | 0.8346 | 0.0938 | `ngram=(1,2)`，`max_features=20000` |
| TF-IDF 基线 | Linear SVM (`balanced`) | 0.8492 | 0.5980 | 0.8400 | 0.0312 | Accuracy 高但 neutral 召回极低 |
| TF-IDF 基线 | Random Forest (`balanced`) | 0.8450 | **0.6073** | 0.8370 | 0.0625 | Phase 2 Macro F1 最优模型 |
| Embedding + 线性分类 | MiniLM (`all-MiniLM-L6-v2`) + LR | 0.8198 | **0.6163** | 0.8422 | 0.1562 | **仅提取语义向量分类（非微调）** |
| Transformer 真微调 | **DistilBERT (`distilbert-base-uncased`)** | **0.8547** | **0.6485** | **0.8609** | **0.1875** | **自定义 PyTorch 训练循环**（`AdamW`、类别加权 `CrossEntropyLoss`、CPU 2 epochs；*未使用* `transformers.Trainer`） |
| 二分类对照 *（剔除 neutral）* | TF-IDF + Logistic Regression | 0.9225 | **0.9215** | 0.9225 | N/A | 印证 `rating=3` 语义模糊是三分类核心瓶颈 |

详细中文建模报告：
- [`reports/model_evaluation_report_zh.md`](reports/model_evaluation_report_zh.md)
- [`reports/embedding_model_report_zh.md`](reports/embedding_model_report_zh.md)
- [`reports/distilbert_finetuning_report_zh.md`](reports/distilbert_finetuning_report_zh.md)
- [`reports/binary_sentiment_report_zh.md`](reports/binary_sentiment_report_zh.md)

---

## 5. 向量检索与证据受限 RAG

- **双集合 Chroma 设计（`src/build_vectorstore.py`、`src/rag_engine.py`）**：
  - `ola_all_reviews`（3,578 条全量评论，已回填负面评论聚类主题 metadata）
  - `ola_negative_reviews`（1,888 条负面评论，用于聚焦投诉痛点检索）
- **证据受限总结层（`src/llm_summarizer.py`、`src/rag_pipeline.py`）**：
  - **默认安全 Mock 模式**：`generation_mode="mock"` 无需 API Key，按 Top-k 证据主导情感动态确定主结论语气，防止正向查询混入少量差评时被误总结为纯抱怨。
  - **可选 OpenAI-compatible API 模式**：从本地 `.env` 读取 `LLM_API_KEY`（回退 `OPENAI_API_KEY`）、`LLM_BASE_URL` 与 `LLM_MODEL`，要求严格 JSON 输出，逐条校验 `evidence_used.review_id` 必须来自本次检索证据，遇到正负混合证据或 Top-1 极性冲突时显式写入 warnings，解析或请求失败自动安全降级至 Mock。
  - **UI 防误触护栏**：Streamlit 页面默认关闭外部 API（`allow_external_api=False`），必须由用户显式勾选确认才会发起外部请求。

---

## 6. 确定性 Tool Router

实现于 [`src/tool_router.py`](src/tool_router.py) 与 [`src/agent_tools.py`](src/agent_tools.py)，**零重型编排框架依赖**：

- 将中英文用户问题确定性分类为 8 类意图：`project_overview`、`model_performance`、`negative_topics`、`retrieval_search`、`rag_summary`、`quality_safety`、`limitations`、`unknown`。
- 将 7 类业务意图映射至明确本地工具（`src/agent_tools.py` 中另含未接入 Router 的 `get_retrieval_evaluation_tool`）。
- 对 `top_k` 执行 `[1, 10]` 范围钳位、校验集合白名单、对重型 Chroma/Embedding 采用延迟导入；对 `unknown` 领域外问题安全返回项目范围提示而不调用任何工具，并始终保持 `external_api_called=False`。

---

## 7. 轻量级单轮 AI Analyst Orchestrator

实现于 [`src/ai_analyst_agent.py`](src/ai_analyst_agent.py)，复用 `route_query()`：

- 将各工具异构返回统一为稳定协议字段：`agent_type`、`is_full_agent`（恒为 `False`）、`query`、`intent`、`selected_tool`、`answer`、`evidence`、`metrics`、`warnings`、`limitations`、`external_api_called`（恒为 `False`）、`source_trace`、`status`。
- 对运行时异常与告警执行自动凭据脱敏（`[REDACTED]`）。
- **为什么 V1.0 暂未引入 LangChain / LangGraph？** 单轮确定性路由与模板编排用纯 Python 实现更轻、更快、100% 可单测且易于审计。完整架构取舍见：
  - [`docs/AGENT_ORCHESTRATOR_FEASIBILITY.md`](docs/AGENT_ORCHESTRATOR_FEASIBILITY.md)
  - [`docs/AGENT_ORCHESTRATOR_INTERFACE_DRAFT.md`](docs/AGENT_ORCHESTRATOR_INTERFACE_DRAFT.md)

---

## 8. 评估与验证体系

| 评估产出 | 类型与范围 | 报告链接 |
|---|---|---|
| 负面主题聚类 | 无监督 KMeans（`k=7`，Silhouette `0.1201`） | [`reports/topic_clustering_report_zh.md`](reports/topic_clustering_report_zh.md) |
| 检索层与弱监督评估 | 18 条固定查询 × 双 Chroma 集合 | [`reports/rag_retrieval_report_zh.md`](reports/rag_retrieval_report_zh.md)、[`reports/retrieval_evaluation_summary_zh.md`](reports/retrieval_evaluation_summary_zh.md) |
| Grounded 总结与质量护栏 | 7 条本地 mock + fake-API 示例（规则护栏） | [`reports/llm_summary_report_zh.md`](reports/llm_summary_report_zh.md)、[`reports/summary_quality_evaluation_report_zh.md`](reports/summary_quality_evaluation_report_zh.md) |
| 真实外部 API 冒烟验证 | DeepSeek 3 条固定查询（`deepseek-v4-pro`） | [`reports/real_api_summary_validation_summary_zh.md`](reports/real_api_summary_validation_summary_zh.md) |
| 确定性 Tool Router 评估 | 48 条固定中英文查询（`intent-only`） | [`reports/tool_router_eval_summary.md`](reports/tool_router_eval_summary.md)、[`reports/tool_router_eval_results.json`](reports/tool_router_eval_results.json) |
| 单轮 AI Analyst 评估 | 32 条固定中英文查询（结构/安全/降级） | [`reports/ai_analyst_agent_eval_summary.md`](reports/ai_analyst_agent_eval_summary.md)、[`reports/ai_analyst_agent_eval_results.json`](reports/ai_analyst_agent_eval_results.json) |

---

## 9. Dashboard 界面展示

以下 6 张主图均采集自本地真实运行的 Streamlit 工作台（`app/streamlit_app.py`），完整 **18 张正式截图画廊**见 [`assets/screenshots/README.md`](assets/screenshots/README.md)。

### 项目概览与模型对比
![Project Overview](assets/screenshots/phase_7_7_1_final_dashboard/01_project_overview.png)
![Model Performance](assets/screenshots/phase_7_7_1_final_dashboard/03_model_performance.png)

### 检索质量评估与 Grounded RAG 总结工作台
![Retrieval Evaluation Overview](assets/screenshots/phase_7_7_1_final_dashboard/05_retrieval_evaluation_overview.png)
![RAG Summary Demo](assets/screenshots/phase_7_7_1_final_dashboard/07_rag_summary_demo.png)

### 轻量级单轮 AI Analyst 与质量安全护栏
![AI Analyst Overview](assets/screenshots/phase_7_7_1_final_dashboard/09_ai_analyst_overview.png)
![Quality and Safety Overview](assets/screenshots/phase_7_7_1_final_dashboard/12_quality_and_safety_overview.png)

---

## 10. 运行与分层复现指南（Tiered Reproducibility）

由于原始评论 CSV、模型权重与本地 Chroma 向量库未随公开仓库上传，项目提供 **Level A–E 五层清晰可复现路径**：

### 环境准备
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### Level A — 仓库审阅与 Clean-Clone 单元测试（立即可跑）
克隆仓库即可直接审阅全部源码、脱敏指标（`models/public_model_metrics.json`）、精选报告与 18 张正式截图，并运行 **19 个无外部资产依赖测试模块（共 195 项测试全通过，0 失败）**：

```bash
python -m unittest   tests.test_agent_tools   tests.test_ai_analyst_agent   tests.test_ai_analyst_agent_evaluation   tests.test_ai_analyst_tab   tests.test_binary_sentiment_experiment   tests.test_data_preprocessing   tests.test_evaluate_models   tests.test_evaluate_retrieval   tests.test_finetune_distilbert   tests.test_llm_api_mode   tests.test_llm_summarizer   tests.test_rag_engine   tests.test_rag_pipeline   tests.test_real_api_summary_examples   tests.test_streamlit_app   tests.test_tool_router   tests.test_tool_router_evaluation   tests.test_topic_clustering   tests.test_train_embedding_model -v
```

运行轻量级单轮 AI Analyst 命令行演示（无需向量库或 API Key）：
```bash
python tools/run_ai_analyst_agent_demo.py
```

> **资产依赖测试说明**：另外 2 个模块（`tests.test_dashboard_data` 中 6/14 用例、`tests.test_summary_quality_evaluation` 中 1/12 用例）显式校验本地生成的评论级 CSV 与原始证据 JSON，未以 `unittest.skip` 掩盖依赖；完成 Level C 本地重建后即可运行 `python -m unittest discover -s tests -v`（全量 221 项测试通过）。

### Level B — 启动本地 Streamlit Dashboard（静态与安全降级视图）
```bash
streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8601
# Windows 亦可直接双击或运行：
# run_app.bat
```
缺少本地生成的数据/向量库时，安全读取层（`src/dashboard_data.py`）会优雅展示提示与空状态，不会崩溃。

### Level C — 本地重建向量库并体验实时检索 / Mock RAG
> **注意**：`mock` 模式仅替代 LLM 生成，仍需先对本地 Chroma 执行真实语义检索。

1. 将合法获取的 `OlaCustomerReviews.csv` 放入 `data/raw/OlaCustomerReviews.csv`。
2. 依次运行清洗、主题聚类与 Chroma 建库：
   ```bash
   python src/data_preprocessing.py
   python src/topic_clustering.py
   python src/build_vectorstore.py
   ```
3. 启动 Dashboard（Level B）即可体验完整 **RAG Summary Demo（mock 模式）** 与 **AI Analyst** 检索/总结功能。

### Level D — 可选真实外部 API 模式
1. 复制 `.env.example` 为 `.env`（`.env` 已被 `.gitignore` 忽略，永不提交）。
2. 填入 OpenAI-compatible 服务的 `LLM_PROVIDER`、`LLM_API_KEY`、`LLM_BASE_URL` 与 `LLM_MODEL`。
3. 在 Streamlit **RAG Summary Demo** 页选择 `api` 模式并手动勾选外部 API 确认框。

### Level E — 全量模型复现训练
完成 Level C 生成 `data/processed/ola_reviews_labeled.csv` 后依次运行：
```bash
python src/train_baseline_models.py
python src/train_embedding_model.py
python src/finetune_distilbert.py
python src/binary_sentiment_experiment.py
```

---

## 11. 仓库目录结构

```text
Ola-public/
├─ app/
│  └─ streamlit_app.py                  # 7 页签 Streamlit 本地工作台
├─ src/                                 # 数据清洗、多范式建模、RAG、Tool Router 与 Orchestrator 核心源码
├─ tools/                               # CLI 演示脚本与固定评估器（Tool Router / AI Analyst）
├─ tests/                               # 21 个产品测试模块（195 项 clean-clone 单测 + 2 个资产依赖套件）
├─ docs/                                # Agent Orchestrator 可行性评审与接口设计追踪文档
├─ reports/                             # 精选建模报告、脱敏检索/RAG/护栏报告与固定评估结果
├─ data/processed/
│  ├─ preprocessing_summary.json        # 纯聚合统计计数（无原始评论）
│  └─ retrieval_eval_queries.json       # 18 条固定检索评估查询集
├─ models/
│  └─ public_model_metrics.json         # 脱敏聚合指标快照（0 绝对路径、0 review_id）
├─ assets/
│  ├─ figures/                          # 14 张正式模型与聚类图表
│  └─ screenshots/phase_7_7_1_final_dashboard/  # 18 张正式 Dashboard 截图
├─ .env.example                         # 环境变量模板（敏感字段为空）
├─ .gitignore                           # 公开仓安全忽略规则
├─ CHANGELOG.md                         # 精简版公开里程碑变更日志
├─ LICENSE                              # MIT 开源协议
├─ requirements.txt                     # 锁定核心依赖（无 LangChain / LangGraph）
├─ run_app.bat                          # Windows 一键启动脚本（127.0.0.1:8601）
├─ README.md                            # 英文首页说明
└─ README_ZH.md                         # 中文首页说明
```

---

## 12. 数据与模型资产边界说明

为遵守数据隐私合规、第三方数据集再分发边界与轻量 Git 规范，本公开仓库**明确不包含**：
- 原始与行级评论数据（`data/raw/OlaCustomerReviews.csv`、`ola_reviews_labeled.csv`、`negative_reviews_with_topics.csv`、含原始评论样本的 `topic_summary.csv`、`embedding_split_metadata.json` 与 `*.npy` 向量文件）。
- 大体积模型权重与向量库二进制文件（`models/distilbert/` 约 269 MB、`*.pkl`、`vectorstore/chroma/`、`.cache/`）。
- 含原始评论正文或行级 UUID `review_id` 的明细日志。
- 本地 `.env` 密钥与内部开发过程治理日志。

---

## 13. 能力边界与诚实局限

- **非生产 / 非云部署系统**：定位为本地可审计的求职作品集与面试演示工作台。
- **非完整自主 Agent**：当前 V1.0 中的 AI Analyst（`src/ai_analyst_agent.py`）是**轻量级单轮编排器**（`is_full_agent=False`），无多轮记忆、无 planner、无自主循环，未引入 LangChain / LangGraph。
- **规则路由边界**：`src/tool_router.py` 为确定性中英文规则路由，固定 48/32 条查询集上的 `1.0000` 仅证明规则集内一致性，不代表开放域语义路由能力。
- **Mock 优先与小样例 API 验证**：默认 `mock` 模式（`external_api_called=False`），DeepSeek 仅覆盖 3 条查询的真实 API 冒烟验证。
- **评估口径边界**：检索评估为弱监督评估（非人工 Gold IR Benchmark），Summary Quality Guard 为轻量级规则护栏（非完整语义幻觉评测）。

---

## 开源协议

本仓库原创代码与文档采用 [MIT License](LICENSE) 开源。
