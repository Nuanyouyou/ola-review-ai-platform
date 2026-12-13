<div align="center">

# 🚕 Ola 网约车用户体验智能分析平台

**简体中文** | [English](README_EN.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#快速开始)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?logo=langchain&logoColor=white)](#系统架构)
[![Hybrid RAG](https://img.shields.io/badge/RAG-BM25%20%2B%20RRF%20%2B%20Rerank-7C3AED)](#核心亮点)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)](#api-概览)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](#docker-一键运行)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981)](LICENSE)

基于 **3,578 条真实网约车用户评论**打造的 **Agentic RAG 与 NLP 用户体验分析平台**。集成多范式情感建模、负面痛点主题聚类、混合检索与精排、LangGraph 多步多轮自修正 Agent，以及带实时 SSE 推送的 FastAPI + Streamlit 工作台，帮助团队从海量非结构化评价中快速定位投诉根因并生成带真实评论证据的改进建议。

</div>

> **隐私与运行说明**：为保护第三方评论隐私并保持仓库轻量，公开仓不包含原始评论 CSV、模型权重与本地 Chroma 数据库文件；支持默认离线模式（`allow_external_api = False`）开箱运行全部单元测试与界面演示。

---

## ✨ 核心亮点

- 🧠 **多范式情感建模与痛点主题挖掘**：在严格防数据泄漏（仅训练集拟合向量化器）的划分下，系统对比 TF-IDF、Sentence-BERT 向量特征分类与自定义 PyTorch 训练循环的 DistilBERT 微调模型，并结合二分类消融定位 3 星中性评论的语义模糊边界；对负面评论进行 KMeans 聚类，提炼司机取消、费用退款、App 登录异常等核心痛点。
- 🔍 **BM25 + RRF 混合召回与 Cross-Encoder 精排**：针对单路向量检索中容易出现的“正面查询召回差评”与精确关键词漏召回问题，构建 `Okapi BM25 + 向量 RRF 融合 + Cross-Encoder 精排 + 保守情感过滤` 四阶段链路，在 36 查询消融上将 Top-1 极性误召回率从 **16.7%** 降至 **0%**，`P@3` 从 **0.86** 提至 **1.00**。
- 🤖 **LangGraph 有状态多步多轮自修正 Agent**：支持单轮跨维度复合对比（例如同时对比司机取消与退款投诉）及 `MemorySaver` 多轮对话记忆；内置证据忠实度护栏，自动拦截伪造评论 ID 或无依据夸大并触发重写修复（最多 2 轮）。
- 📊 **端到端评测与调用链追踪**：内置 30 个中英文端到端测试场景（单维 RAG、多工具对比、多轮记忆、幻觉注入自修正与越界拒答）及线程安全脱敏 JSONL 耗时追踪。
- 🚀 **前后端解耦与双工作台交付**：提供独立 FastAPI 服务（含节点级实时 SSE 流式推送）、AI 工程工作台、经典数据分析看板以及 Docker Compose 一键启动。

---

## 🏗️ 系统架构

```mermaid
flowchart TB
    subgraph Access["1. 双工作台与服务接入层"]
        direction LR
        WB2["🖥️ AI 工程工作台 (:8602)<br/>检索调试 · Agent 对话 · 评测追踪"] --> API["⚡ FastAPI 后端服务<br/>REST + 实时 SSE · :8000"]
        WB1["📊 经典分析看板 (:8601)<br/>数据分布 · 模型对比 · 主题洞察"] --> API
    end

    subgraph Agent["2. LangGraph 有状态多步 Agent 编排"]
        direction TB
        PLAN["1. 意图规划与多工具选择（单轮复合对比 / 多轮追问）"]
        PLAN --> EXEC["2. 协同执行检索与统计工具"]
        EXEC --> GEN["3. 生成带真实评论引用的结构化回答"]
        GEN --> GUARD{"4. 忠实度与引用护栏审核"}
        GUARD -- "伪造引用 / 无证据 (≤2 轮)" --> REV["🔧 自动修正重写"]
        REV --> GUARD
        GUARD -- "审核通过" --> OUT["✅ 最终响应 + MemorySaver 多轮记忆"]
    end

    subgraph Base["3. 混合检索、NLP 模型与观测底座"]
        direction LR
        RET[("🔍 混合检索与精排引擎<br/>BM25 + Chroma 向量 RRF<br/>Cross-Encoder 精排 + 情感过滤")]
        NLP[("🧠 离线 NLP 分析底座<br/>情感模型 (TF-IDF / MiniLM / DistilBERT)<br/>负面痛点 KMeans 聚类")]
        TRACE[("📜 脱敏 JSONL Trace<br/>全链路耗时与工具调用日志")]
    end

    API --> PLAN
    EXEC -. "混合精排召回" .-> RET
    EXEC -. "查询指标与主题" .-> NLP
    OUT -. "写入日志" .-> TRACE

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

## 🖥️ 界面预览

### 1. 混合检索消融总览
![检索消融总览](assets/screenshots/ai_engineering_workbench/01_retrieval_ablation_overview.png)

> 直观对比 4 种检索策略（纯向量、混合 RRF、加 Cross-Encoder 精排、加情感过滤）的排序指标与极性误召回率变化，清晰呈现每一步优化带来的真实增益与耗时权衡。

### 2. 实时混合检索调试实验室
![实时检索调试](assets/screenshots/ai_engineering_workbench/02_retrieval_live_playground.png)

> 支持现场输入任意业务查询并切换不同检索策略，实时展示各阶段检索耗时与召回的真实用户评论证据（含星级、日期与相关性分数），方便直观排查检索 Bad Case。

### 3. LangGraph 多步 Agent 与实时 SSE 节点流
![多步 Agent 与 SSE 追踪](assets/screenshots/ai_engineering_workbench/03_langgraph_multi_step_agent.png)

> 面对跨维度复杂问题（如对比司机取消与退款投诉），前端通过 FastAPI SSE 实时呈现每个节点流转与多工具协同调用轨迹，最终输出带可溯源评论引用的结构化分析与改进建议。

### 4. 30 场景 E2E 评测与调用链 Trace 检查器
![评测与 Trace 观测](assets/screenshots/ai_engineering_workbench/04_e2e_eval_and_trace_inspector.png)

> 集中展示 6 大类共 30 个端到端评测场景的通过情况与响应延迟分布，并可逐条展开 JSONL Trace 记录，查看单次请求的工具调用明细与护栏审核结果。

### 5. FastAPI 服务契约与容器化状态
![API 与容器状态](assets/screenshots/ai_engineering_workbench/05_api_service_and_docker.png)

> 展示后端微服务在线状态、接口清单、向量库就绪度及 Docker Compose 部署入口，保障前后端解耦与离线自动降级体验。

> 完整 23 张工作台与经典数据分析看板截图画廊见 [assets/screenshots/README.md](assets/screenshots/README.md)。

---

## 📊 关键效果摘要

全部建模对比、检索消融、人工标注子集验证与 30 场景 Agent 评测的完整数据均归档于 `reports/`，以下为核心结果摘录：

| 评估模块 | 核心变化 / 实测表现 | 详细报告 |
| --- | --- | --- |
| 🔍 检索消融（36 查询） | 完整混合精排链路将 Top-1 极性误召回率从 **16.7%** 降至 **0%**，`P@3` 从 **0.86** 提至 **1.00** | [检索消融报告](reports/retrieval_ablation_v2_report_zh.md) |
| 📝 人工标注子集验证 | 初始 3 查询 / 19 人工分级样本上，`NDCG@5` 从 **0.39** 提至 **0.63** | [人工标注评测报告](reports/retrieval_gold_eval_v2_report_zh.md) |
| 🧠 情感分类对照 | DistilBERT 微调三分类 Macro F1 最优（**0.65**）；剔除模糊 3 星后的二分类 Macro F1 达 **0.92** | [DistilBERT 报告](reports/distilbert_finetuning_report_zh.md) · [二分类对照](reports/binary_sentiment_report_zh.md) |
| 🤖 30 场景 Agent E2E | 多步对比、多轮记忆、幻觉注入自修正与越界拒答全部通过，离线中位耗时约 **263 ms** | [Agent E2E 报告](reports/agent_e2e_eval_v2_report_zh.md) |
| ✅ 自动化测试 | Clean-Clone 环境 23 个核心测试模块共 **219 项**测试全部通过 | `python -m unittest` |

---

## 🚀 快速开始

### 本地环境安装

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 运行 Clean-Clone 单元测试与本地服务

```bash
# 运行 23 个 Clean-Clone 核心测试模块（无需原始评论 CSV 与 API Key）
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

启动 FastAPI 后端与工作台（Windows 也可直接运行 `run_v2_stack.bat`）：

```bash
# 终端 1：启动 FastAPI（http://127.0.0.1:8000/docs）
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 终端 2：启动 AI 工程工作台（http://127.0.0.1:8602）
streamlit run app/streamlit_v2_workbench.py --server.port 8602

# 可选：启动经典分析看板（http://127.0.0.1:8601）
streamlit run app/streamlit_app.py --server.port 8601
```

### Docker 一键运行

```bash
docker compose up --build
```

启动后访问 `http://127.0.0.1:8602` 打开工作台，访问 `http://127.0.0.1:8000/docs` 查看 API 文档。

### 重建本地向量库与可选外部 API

如已合法获取原始 `OlaCustomerReviews.csv` 并放入 `data/raw/`，可按序重建本地数据与索引：

```bash
python src/data_preprocessing.py
python src/topic_clustering.py
python src/build_vectorstore.py
python tools/evaluate_agent_e2e.py
```

如需接入 OpenAI 兼容大模型，复制 `.env.example` 为 `.env` 填入凭据并在界面或 CLI 中显式开启 `allow_external_api=True`。

---

## 🔌 API 概览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 服务健康检查与向量库状态 |
| `POST` | `/api/v1/retrieve` | 多策略混合检索与分阶段耗时 |
| `POST` | `/api/v1/chat` | LangGraph 多步 Agent 同步对话接口 |
| `POST` | `/api/v1/chat/stream` | 节点级实时 SSE 流式推送接口 |
| `GET` | `/api/v1/analytics/overview` | 情感分布、模型对比与负面主题摘要 |
| `GET` | `/api/v1/eval/summary` | 检索消融与端到端评测汇总 |
| `GET` | `/api/v1/traces/summary` | JSONL Trace 耗时与调用统计 |

---

## 📁 目录结构

```text
ola-review-ai-platform/
├─ api/           # FastAPI 与实时 SSE 后端服务
├─ app/           # AI 工程工作台与经典数据分析看板
├─ src/           # NLP 建模、BM25+RRF 混合检索、精排、LangGraph Agent 与评测
├─ tools/         # 命令行演示与评测入口脚本
├─ tests/         # 单元测试套件（23 个 Clean-Clone 模块 + 2 个本地资产校验模块）
├─ reports/       # 情感建模、检索消融、人工标注与 E2E 评测报告
├─ docs/          # 架构设计与接口说明文档
├─ data/          # 脱敏聚合统计与固定评测查询集
├─ models/        # 脱敏模型聚合指标快照
└─ assets/        # 图表与实景界面截图
```

---

## ⚖️ 边界说明与开源协议

- **隐私与评测口径**：原始评论文件、向量库目录、模型权重与 `.env` 密钥均不纳入公开仓；36 查询消融为结构化弱监督口径，人工相关性验证基于初始 3 查询 / 19 样本子集。
- **离线默认**：默认使用确定性离线路径验证检索编排、多轮记忆与防幻觉自修正；外部大模型与 LLM-as-a-Judge 均为显式按需启用，未开启时不伪造分数。
- **开源协议**：采用 [MIT License](LICENSE)，完整更新记录见 [CHANGELOG.md](CHANGELOG.md)。
