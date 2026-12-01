# AI Analyst Agent Orchestrator 接口草案

> **文档类型：Historical Design Draft**  
> **创建阶段：Phase 7.6.0**  
> **实现状态：Implemented in Phase 7.6.1**  
> **当前 source of truth：`src/ai_analyst_agent.py`、`tests/test_ai_analyst_agent.py`**  
> 本文件保留用于设计决策追踪，不代表当前实现仍未完成。以下“建议”“草案”和 future wording 均为 Phase 7.6.0 的历史设计上下文。

## 1. Proposed API

建议入口：

```python
def run_ai_analyst_agent(
    query: str,
    collection_name: str = "ola_negative_reviews",
    top_k: int = 5,
) -> dict:
    """运行单轮、可解释的本地 AI Analyst Orchestrator。"""
```

建议内部 composition 函数：

```python
def compose_agent_response(router_result: dict) -> dict:
    """把 route_query() 输出规范化为稳定的用户回答 schema。"""
```

建议数据流：

```text
run_ai_analyst_agent()
-> route_query()
-> compose_agent_response()
-> stable response dict
```

`run_ai_analyst_agent()` 不复制 intent classification，不直接选择工具，也不绕过 `route_query()`。

## 2. Proposed Output Schema

```json
{
  "agent_type": "lightweight_single_turn_ai_analyst",
  "is_full_agent": false,
  "query": "展示模型表现",
  "intent": "model_performance",
  "selected_tool": "get_model_performance_tool",
  "answer": "当前三分类模型中，DistilBERT true fine-tuning 的 Macro F1 最高，为 0.6485。",
  "evidence": [],
  "metrics": {
    "selection_metric": "Macro F1"
  },
  "warnings": [],
  "limitations": [
    "MiniLM embedding classification is not fine-tuning."
  ],
  "external_api_called": false,
  "source_trace": {
    "router": "src.tool_router.route_query",
    "tool_name": "get_model_performance_tool",
    "source_files": [
      "models/model_metrics.json",
      "src/dashboard_data.py"
    ]
  }
}
```

### 字段约束

| Field | Type | Required | 说明 |
|---|---|---:|---|
| `agent_type` | string | yes | 固定为 `lightweight_single_turn_ai_analyst` |
| `is_full_agent` | boolean | yes | 固定为 `false` |
| `query` | string | yes | 原始用户输入 |
| `intent` | string | yes | 来自 Router |
| `selected_tool` | string / null | yes | 来自 Router |
| `answer` | string | yes | 模板化、证据受限的用户回答 |
| `evidence` | array | yes | 真实检索 evidence；无 evidence 时为空 |
| `metrics` | object | yes | 模型、检索或质量指标；不适用时为空 |
| `warnings` | array | yes | Router 和 tool warnings 的完整透传 |
| `limitations` | array | yes | Router 和 tool limitations 的完整透传 |
| `external_api_called` | boolean | yes | Phase 7.6.1 固定为 `false` |
| `source_trace` | object | yes | Router、tool 和 source files 的审查信息 |

## 3. Intent-specific Response Expectations

### `project_overview`

- `answer`：当前 checkpoint、数据规模、已完成能力的短摘要。
- `metrics`：评论总数和 sentiment distribution。
- `evidence`：空数组。
- 必须说明本地 demo、非生产、非完整 Agent。

### `model_performance`

- `answer`：优先按 Macro F1 总结三分类模型，并区分二分类对照。
- `metrics`：TF-IDF、MiniLM、DistilBERT 和 binary experiment 指标。
- 必须说明 MiniLM 不是 fine-tuning，二分类移除了 neutral。

### `negative_topics`

- `answer`：总结返回的 top topics，不推断超出工具 payload 的比例。
- `evidence`：可包含 representative reviews。
- `metrics`：topic size、share、`k`。
- 必须保留 exploratory taxonomy warning。

### `retrieval_search`

- `answer`：说明找到多少条相关评论，并提示用户查看 evidence。
- `evidence`：直接来自 `retrieved_evidence`。
- `metrics`：可包含 result count、collection 和 `top_k`。
- evidence 为空时不得生成具体投诉结论。

### `rag_summary`

- `answer`：来自已有 grounded summary 的核心结论。
- `evidence`：来自 `evidence_used` 或 `retrieved_reviews`，不得新造 review。
- `metrics`：可包含 grounding checks。
- 必须保留 mixed evidence、fallback 和 evidence scope 限制。
- 默认 mock mode，`external_api_called=False`。

### `quality_safety`

- `answer`：概括 summary quality guard 和历史 3-query API smoke validation。
- `metrics`：citation validity、schema consistency、unsupported claims 等已有指标。
- 必须说明它是 lightweight engineering guard，不是完整 hallucination benchmark。

### `limitations`

- `answer`：直接列出当前项目不能做什么。
- `evidence`：空数组。
- 必须说明非生产系统、非云部署、非完整 Agent、无 LangChain / LangGraph。

### `unknown`

- `selected_tool`：`null`。
- `answer`：说明当前支持的问题范围，并邀请用户改问项目概览、模型、主题、检索、RAG、质量或边界。
- `evidence` 和 `metrics`：空。
- 不回答天气、股票、订餐等项目外问题。

## 4. Safety Rules

- 不调用外部 API。
- 不读取 `.env`。
- 不输出或记录任何真实 credential。
- 不编造 evidence。
- 不隐藏 warnings。
- 不隐藏 limitations。
- 不覆盖历史 evaluation 报告。
- 不写入新的业务报告。
- 不启动 Streamlit。
- 不修改历史模型、检索或质量指标。
- 不训练模型。
- 不构建或重建 vectorstore。
- 不把 mock composition 写成真实 LLM generation。
- 不把固定 query set 的 1.0000 写成开放域 Agent 能力。

## 5. Error Handling Draft

### Empty query

返回 `intent="unknown"`，并在 warnings 中提示输入不能为空。

### Router warning

保留 Router 的 `status`、warnings 和 limitations；answer 只描述已确认的数据。

### Tool error

返回稳定 schema，`answer` 说明本地工具未成功执行，不生成替代数据。

### Missing evidence

`evidence=[]`，answer 明确说明当前没有足够 evidence，不能形成结论。

### Unexpected payload shape

使用空数组 / 空对象 fallback，并在 warnings 中记录结构化 payload 不完整。不得通过读取其他文件临时补数据。

## 6. Source Trace Draft

建议保留：

```json
{
  "router": "src.tool_router.route_query",
  "intent": "retrieval_search",
  "tool_name": "search_reviews_tool",
  "tool_status": "ok",
  "source_files": [
    "src/rag_engine.py",
    "vectorstore/chroma"
  ]
}
```

`source_trace` 只记录模块和项目相对路径，不记录本地绝对路径、环境变量或凭据。

## 7. Future Optional Extension

LangChain adapter 只是 future optional：

- 仅在需要第三方 tool schema、真实 LLM tool calling 或 provider adapter 时考虑。
- 不应为了简历关键词包装现有 Python 函数。

LangGraph 只是 future optional：

- 仅在确实需要多步骤 state graph、条件回环、人工审核节点或可恢复执行时考虑。
- 当前单轮 `route -> compose` 流程不需要 graph runtime。

这些扩展都不是 Phase 7.6.0 或推荐的最小 Phase 7.6.1 已完成功能。
