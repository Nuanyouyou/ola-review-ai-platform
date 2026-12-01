# AI Analyst Agent Orchestrator Evaluation Summary

- Phase: `Phase 7.6.3`
- Created at: `2026-06-11T08:25:49.139426+00:00`
- Collection: `ola_negative_reviews`
- top_k: `3`

## Evaluation Goal

评估本地 lightweight single-turn AI Analyst Orchestrator 在固定中英文 query set 上的输出协议、路由一致性、结构化 evidence、安全边界和 unknown fallback。

## Query Set Size

- Total queries: `32`
- Language coverage: `{"en": 16, "zh": 16}`

## Intent Coverage

`{"limitations": 4, "model_performance": 4, "negative_topics": 4, "project_overview": 4, "quality_safety": 4, "rag_summary": 4, "retrieval_search": 4, "unknown": 4}`

## Overall Metrics

- intent_accuracy: `1.0000`
- selected_tool_accuracy: `1.0000`
- schema_validity_rate: `1.0000`
- answer_non_empty_rate: `1.0000`
- required_answer_terms_rate: `1.0000`
- checkpoint_consistency_rate: `1.0000`

## Per-intent Metrics

| Group | Queries | Intent Accuracy | Tool Accuracy | Schema Validity | Answer Non-empty | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|
| limitations | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| model_performance | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| negative_topics | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| project_overview | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| quality_safety | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| rag_summary | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| retrieval_search | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| unknown | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Chinese vs English Metrics

| Group | Queries | Intent Accuracy | Tool Accuracy | Schema Validity | Answer Non-empty | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|
| en | 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| zh | 16 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Schema Validity

- schema_validity_rate: `1.0000`
- field_type_valid_rate: `1.0000`

## Answer Non-empty Rate

- answer_non_empty_rate: `1.0000`

## Evidence / Metrics / Warnings / Limitations Checks

- evidence_valid_rate: `1.0000`
- evidence_structured_items_rate: `1.0000`
- evidence_source_backed_rate: `1.0000`
- evidence_expectation_match_rate: `1.0000`
- Semantic relevance evaluated: `False`
- `metrics`、`warnings`、`limitations`、`source_trace` 均执行字段类型检查。

## Unknown Fallback

- unknown_fallback_accuracy: `1.0000`

## External API Safety

- external_api_called_count: `0`
- is_full_agent_true_count: `0`

## Sensitive Leakage Check

- sensitive_leakage_count: `0`
- 检查仅识别疑似真实 credential value，不把正常的安全边界术语说明计为泄漏。

## Error Cases

- None.

## Current Limitations

- This evaluation uses a fixed 32-query set and is not an open-domain benchmark.
- Evidence checks validate structure and source trace, not human-judged semantic relevance.
- The Orchestrator remains local, single-turn, rule-based, and not a full Agent.

## Recommended Next Step

- 如果 error cases 为空，可进入 Phase 7.7 Dashboard polish / screenshots update。
- 如果存在稳定复现的输出问题，先进入 Phase 7.6.4 Agent Output Fix。
- 暂不升级多轮 Agent，也不为了框架展示引入额外 orchestration framework。
