# AI Analyst Agent Orchestrator 可行性评审

> **文档类型：Historical Feasibility Review**  
> **创建阶段：Phase 7.6.0**  
> **后续状态：Phase 7.6.1 已实现 lightweight single-turn Orchestrator；Phase 7.6.2 已接入 Streamlit；Phase 7.6.3 已完成固定 32-query evaluation。**  
> **当前 source of truth：`src/ai_analyst_agent.py`、`tests/test_ai_analyst_agent.py`、`reports/ai_analyst_agent_eval_results.json`**  
> 评审日期：2026-06-06。本文件保留原始可行性判断和建议，不代表当前实现仍处于待评审状态。

## 1. 当前项目状态摘要

当前项目已经具备以下与 AI Analyst 相关的基础：

- `src/agent_tools.py`：把项目概览、模型指标、负面主题、检索、RAG 总结、质量安全和边界说明封装为本地工具。
- `src/tool_router.py`：使用 deterministic keyword / rule-based 规则识别 `intent`，并选择一个本地工具。
- Streamlit `AI Analyst` tab：只有用户点击“开始分析”后才调用 `route_query()`，并展示结构化结果。
- 固定中英文 Tool Router evaluation query set：48 条 query，中文 24 条、英文 24 条，覆盖 8 类 intent。
- Phase 7.5.3 评估结果：

| Metric | Value |
|---|---:|
| intent_accuracy | 1.0000 |
| selected_tool_accuracy | 1.0000 |
| unknown_fallback_accuracy | 1.0000 |
| external_api_called_count | 0 |
| sensitive_leakage_count | 0 |

这些结果只说明当前 Router 在固定 48-query set 上全部命中。它不是开放域语义路由评估，不是人工 gold benchmark，也不能证明完整 Agent 能力。

## 2. 是否需要 Agent Orchestrator

### 2.1 当前 Tool Router 已经能做什么

当前 Tool Router 已经能够：

- 接收单条用户 query。
- 识别 8 类 intent。
- 为支持的 intent 选择一个明确工具。
- 调用已有本地工具。
- 返回 `tool_result`、`warnings`、`limitations` 和 `external_api_called`。
- 对 `unknown` intent 安全 fallback，不调用工具。
- 对 retrieval / RAG 参数执行 collection 和 `top_k` 边界控制。
- 保持 RAG summary 默认使用 mock mode。

对于“展示路由过程”和“检查本地工具输出”这两个目标，当前 Tool Router 已经足够。

### 2.2 当前 Tool Router 不能做什么

当前 Tool Router 不负责：

- 把不同工具的结构化 payload 转成统一、易读的用户回答。
- 为不同 intent 统一抽取 `evidence`、`metrics` 和关键结论。
- 提供稳定的 AI Analyst 输出 schema。
- 在回答层统一保留 source trace、warnings 和 limitations。
- 管理多步骤任务、跨轮记忆或 autonomous planning。
- 进行开放域 semantic routing。

因此，当前系统的主要缺口不是“不会选工具”，而是“缺少一个统一、可解释的回答编排层”。

### 2.3 Agent Orchestrator 的增量价值

一个受控的轻量 Orchestrator 可以带来以下增量：

- 把 Router 与各工具的不同 payload 统一成稳定输出。
- 让 Dashboard / CLI 使用同一种回答结构。
- 将 evidence、metrics、warnings、limitations 和 source trace 保持为一级字段。
- 为 `unknown`、warning 和 error 状态提供一致的用户提示。
- 让面试展示从“看原始 JSON”提升为“看可解释的分析回答和依据”。
- 为后续单独评估回答编排质量提供清晰边界。

### 2.4 是否值得做

**结论：有条件值得做。**

如果目标是继续提升本地 portfolio demo 的可读性和工程完整度，增加一个轻量、单轮、deterministic 的回答编排层是合理的。它复用现有 Router 和工具，不需要新增模型、外部 API 或复杂框架。

如果目标只是给简历增加“Agent”关键词，则不值得做。当前项目不需要为了命名而引入 planner、memory、autonomous loop 或框架依赖。

## 3. 推荐定位

推荐定位：

```text
单轮、可解释、工具增强型 AI Analyst Orchestrator
```

它的职责是：

```text
用户 query
-> route_query()
-> 读取单个 tool_result
-> 规范化 evidence / metrics / warnings / limitations
-> 生成结构化用户回答
```

它不是：

- 完整多轮 Agent。
- 生产级 Agent。
- autonomous agent。
- LLM semantic router。
- LangChain Agent。
- LangGraph workflow。

## 4. 最小 Orchestrator 应该做什么

Phase 7.6.1 的最小实现应当：

1. 接收用户 query、collection 和 `top_k`。
2. 调用现有 `route_query()`，不复制 Router 规则。
3. 获取 `intent`、`selected_tool`、`tool_result`、`warnings`、`limitations`。
4. 按 intent 把已有结构化数据整理为用户可读的 `answer`。
5. 将真实 review evidence 保留在独立 `evidence` 字段中。
6. 将模型、检索或质量指标保留在独立 `metrics` 字段中。
7. 始终透传 warnings 和 limitations，不静默丢弃。
8. 始终返回 `external_api_called=False`。
9. 对 `unknown` intent 返回安全 fallback，不猜测项目外答案。
10. 对 warning / error 状态说明本地依赖或 evidence 不足，不伪造结果。
11. 返回稳定 schema，供 Dashboard、CLI 和测试复用。

回答生成应优先使用模板化 composition，而不是调用 LLM。这样更符合当前“不调用外部 API”和“可解释”的边界。

## 5. 最小 Orchestrator 不应该做什么

- 不自动调用外部 API。
- 不读取 `.env`。
- 不做多轮记忆。
- 不做 autonomous planning。
- 不实现 planner / executor loop。
- 不在一个请求中自动串联多个重型工具。
- 不重训模型。
- 不重建 vectorstore。
- 不修改 raw data。
- 不隐藏 warnings 或 limitations。
- 不编造 evidence、指标、比例或因果结论。
- 不把 mock mode 描述成真实外部 LLM。
- 不把弱监督检索评估描述成人工 gold benchmark。
- 不把固定 query set 的 1.0000 描述成开放域能力。
- 不把输出命名为生产级 Agent 结果。

## 6. 是否需要 LangChain

### 可能收益

- 标准化 Tool schema。
- 提供现成的 Agent / Tool 抽象。
- 后续接入 LLM tool calling 时可减少部分适配代码。

### 当前成本

- 增加依赖、版本兼容和调试复杂度。
- 把当前清晰的函数调用包装成更深的抽象层。
- 容易让项目看起来像框架演示，而不是业务问题解决方案。
- 当前没有 LLM planner、动态多工具选择或复杂 callback 的真实需求。
- 会增加测试和面试解释成本。

### 结论

**Phase 7.6.1 暂不建议引入 LangChain。**

当前需求只是在 `route_query()` 结果上增加一个稳定的回答 composition 层，普通 Python 函数已经足够。如果未来需要标准化第三方 tool schema、真实 LLM tool calling 或多 provider adapter，再单独评估 LangChain。

## 7. 是否需要 LangGraph

### 当前是否需要 state graph

当前流程是单轮、单路由、单工具调用，没有持久 state，也没有分支后回环。现阶段不需要 graph state。

### 潜在多步骤需求

未来可能出现：

```text
retrieve -> summarize -> quality check -> revise
```

但当前 grounded RAG pipeline 已经处理 retrieval 和 summary，quality guard 也有独立实现。本阶段没有证据说明必须通过图状态把这些步骤重组为 Agent workflow。

### 当前成本

- 引入节点、边、state schema、checkpoint 和执行图概念。
- 增加依赖与调试面。
- 容易把一个简单单轮 composition 问题过度工程化。

### 结论

**Phase 7.6.1 暂不建议引入 LangGraph。**

只有未来确实需要可恢复的多步骤状态流、条件回环或人工审核节点时，LangGraph 才可能产生明确价值。

## 8. 推荐 Phase 7.6.1 实现范围

建议只新增：

```text
src/ai_analyst_agent.py
tests/test_ai_analyst_agent.py
tools/run_ai_analyst_agent_demo.py  # 可选
```

建议公开函数：

```python
def compose_agent_response(router_result: dict) -> dict:
    ...


def run_ai_analyst_agent(
    query: str,
    collection_name: str = "ola_negative_reviews",
    top_k: int = 5,
) -> dict:
    ...
```

建议返回字段：

- `agent_type`
- `is_full_agent`
- `query`
- `intent`
- `selected_tool`
- `answer`
- `evidence`
- `metrics`
- `warnings`
- `limitations`
- `external_api_called`
- `source_trace`

固定边界：

```text
agent_type = "lightweight_single_turn_ai_analyst"
is_full_agent = False
external_api_called = False
```

Phase 7.6.1 不应修改 `src/tool_router.py` 的路由规则，也不应修改现有工具的核心实现。

## 9. 推荐测试计划

### Schema 与基础行为

- 返回所有必需字段。
- 字段类型稳定。
- `agent_type` 固定。
- `is_full_agent=False`。
- `external_api_called=False`。

### 安全

- 不导入 OpenAI、LangChain 或 LangGraph。
- 不读取 `.env`。
- 输出不包含 credential-like 内容。
- 不自动调用外部 API。

### Intent 场景

- `unknown`：不调用项目工具，返回支持范围提示。
- `project_overview`：回答包含 checkpoint 与边界。
- `model_performance`：保留 Macro F1 和方法边界。
- `negative_topics`：保留主题数据和 exploratory warning。
- `retrieval_search`：保留真实 retrieved evidence。
- `rag_summary`：保留 summary、evidence 和 grounding limitations。
- `quality_safety`：保留质量指标和 benchmark 边界。
- `limitations`：明确不是完整 Agent、生产系统或云部署。

### 异常与回归

- Router warning / error 被透传。
- 缺失 `tool_result` 时安全 fallback。
- evidence 为空时不生成强结论。
- 不改变现有 48-query Tool Router evaluation 结果。

## 10. 风险和边界

| 风险 | 控制方式 |
|---|---|
| 被误解为完整 Agent | 固定返回 `is_full_agent=False`，README 和 UI 明确单轮轻量定位 |
| 过度工程化 | 仅做 Python composition，不引入 planner、memory、LangChain、LangGraph |
| 固定 query set 1.0000 被夸大 | 所有文档注明它不是开放域评估 |
| answer 隐藏 evidence | evidence 作为一级字段，并保留 source trace |
| answer 隐藏风险 | warnings 和 limitations 必须透传 |
| mock mode 被误解为真实 LLM | 明确模板化 / mock composition，不描述为外部 LLM 生成 |
| 工具 payload 差异过大 | 在 composition 层做 intent-specific normalization，不修改底层工具 |

## 11. 推荐结论

1. **建议在用户明确授权后进入 Phase 7.6.1。**
2. Phase 7.6.1 只实现 lightweight single-turn AI Analyst Orchestrator。
3. 暂不引入 LangChain。
4. 暂不引入 LangGraph。
5. 不实现多轮记忆、planner、autonomous loop 或 LLM semantic routing。
6. 首先实现稳定 output schema、intent-specific composition 和安全测试。
7. 保持 Router、RAG、retrieval、模型和 vectorstore 现有稳定逻辑不变。

该方案能增加用户回答层和项目展示价值，同时保持当前系统可解释、可测试、可控。
