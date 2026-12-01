# Tool Router Evaluation Summary（Phase 7.5.3）

## 评估目标

使用 Phase 7.5.2 的固定中英文 query set，验证 Phase 7.5.3 小范围上下文消歧修复后的 rule-based Tool Router。评估关注 `intent`、`selected_tool`、`unknown` fallback 和本地安全边界。

## Query Set

- mode: `intent-only`
- total_queries: `48`
- query_set_path: `reports/tool_router_eval_queries.json`
- intent_coverage: `{'limitations': 6, 'model_performance': 6, 'negative_topics': 6, 'project_overview': 6, 'quality_safety': 6, 'rag_summary': 6, 'retrieval_search': 6, 'unknown': 6}`
- language_coverage: `{'en': 24, 'zh': 24}`

## 修复前后对比

| metric | Phase 7.5.2 before | Phase 7.5.3 after |
|---|---:|---:|
| intent_accuracy | 0.9167 | 1.0000 |
| selected_tool_accuracy | 0.9167 | 1.0000 |

- resolved_baseline_error_case_ids: `['overview_en_003', 'quality_en_003', 'quality_zh_002', 'quality_zh_003']`
- remaining_error_case_ids: `[]`

## 当前总体指标

- intent_accuracy: `1.0000`
- selected_tool_accuracy: `1.0000`
- unknown_fallback_accuracy: `1.0000`
- external_api_called_count: `0`
- sensitive_leakage_count: `0`

## Per Intent Metrics

| group | total | intent_accuracy | selected_tool_accuracy |
|---|---:|---:|---:|
| limitations | 6 | 1.0000 | 1.0000 |
| model_performance | 6 | 1.0000 | 1.0000 |
| negative_topics | 6 | 1.0000 | 1.0000 |
| project_overview | 6 | 1.0000 | 1.0000 |
| quality_safety | 6 | 1.0000 | 1.0000 |
| rag_summary | 6 | 1.0000 | 1.0000 |
| retrieval_search | 6 | 1.0000 | 1.0000 |
| unknown | 6 | 1.0000 | 1.0000 |

## Chinese vs English Metrics

| group | total | intent_accuracy | selected_tool_accuracy |
|---|---:|---:|---:|
| en | 24 | 1.0000 | 1.0000 |
| zh | 24 | 1.0000 | 1.0000 |

## Unknown Fallback

`unknown` query 应返回 `intent=unknown` 和 `selected_tool=null`，避免天气、股票、订餐等项目外问题被强制路由。

## External API Safety

Evaluator 不调用外部 LLM 服务。`intent-only` 仅调用 `classify_intent()`；`route-smoke` 只抽样轻量本地工具，并记录 `external_api_called`。

## Sensitive Leakage Check

每条结果 payload 都会扫描常见 credential-like markers；发布前要求该计数保持为 0。

## Error Cases

- No error cases in this run.

## Current Limitations

- 本评估是固定 query set evaluation，不是人工标注 gold benchmark。
- query set 规模有限，不能证明开放域路由鲁棒性。
- Phase 7.5.3 仍是 deterministic rule-based routing，不是 LLM semantic routing。
- `route-smoke` 设计上避开 retrieval 和 RAG 重型调用。

## Recommended Next Step

- 如果仍有 error cases，后续先进入 Phase 7.5.4 做定向修复。
- 如果固定 query set 表现稳定，再评估 Phase 7.6 最小 AI Analyst Orchestrator 是否有真实展示价值。
- LangChain / LangGraph 仅在确实需要 state management 或复杂 tool orchestration 时再考虑。
