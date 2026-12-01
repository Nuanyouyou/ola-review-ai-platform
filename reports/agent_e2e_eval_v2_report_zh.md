# V2.3 端到端 RAG & LangGraph Agent 自动化评测与可观测性报告

## 1. 评测配置与诚实边界

- **运行模式**：`deterministic_mock`（默认安全离线，未强行消耗外部 API 额度）
- **检索策略**：`hybrid_rerank_filter`（V2.1 BM25 + MiniLM RRF + Cross-Encoder Reranker + Metadata Filter）
- **测试用例总数**：`30`（涵盖 6 大类：单维 RAG、多工具复合对比、多轮记忆追问、系统治理分析、幻觉注入自修正、越界拒答）
- **LLM-as-a-Judge 是否运行**：`False`（框架支持按需开启，未执行时不编造分数）

## 2. 总体端到端工程指标

| Metric | Value |
|---|---:|
| `overall_pass_rate` | **1.0000** |
| `tool_selection_accuracy` | 1.0000 |
| `multi_step_task_success_rate` (复合多工具任务) | 1.0000 |
| `multi_turn_memory_resolution_rate` (多轮记忆追问) | 1.0000 |
| `citation_validity_rate` (引用合法率) | 1.0000 |
| `deterministic_faithfulness_rate` (确定性护栏忠实率) | 1.0000 |
| `refusal_accuracy` (越界/空查询拒答率) | 1.0000 |
| `self_correction_recovery_rate` (幻觉注入自修正恢复率) | 1.0000 |
| `external_api_called_count` | 0 |
| `sensitive_leakage_count` | 0 |

## 3. 分场景（Category）表现

| Category | Cases | Pass Rate | Tool Accuracy | Citation Valid | Faithfulness | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|---:|
| `analytics_governance` | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |
| `multi_tool_compound` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 3.17 |
| `multi_turn_memory` | 8 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.88 |
| `out_of_scope_refusal` | 4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 |
| `self_correction_fault_injection` | 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.00 |
| `single_aspect_rag` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.00 |

## 4. 全链路 Trace 可观测性汇总（JSONL Telemetry）

- `total_traces`: `30`
- `guard_pass_rate`: `1.0000`
- `self_correction_rate`: `0.0667`
- `avg_tool_calls`: `1.60` / `avg_evidence_count`: `4.50`
- `latency_p50_ms`: `263.44 ms` / `latency_p95_ms`: `517.13 ms`
- `total_tokens`: `0` / `estimated_total_cost_usd`: `$0.000000`
- `tool_usage_counts`: `{"get_model_performance": 2, "get_negative_topics": 12, "get_project_limitations": 1, "get_project_overview": 1, "get_quality_safety": 1, "search_reviews_v2": 31}`

## 5. 失败案例

- `failed_cases`: `[]`

## 6. 诚实边界说明

- 当前离线运行验证的是 LangGraph 编排协议、V2.1 真实混合重排检索、多工具协同、多轮 `MemorySaver`、条件边自修正与 JSONL Trace 闭环，不等同于开放域人工语料大规模评测。
- 若需启用 LLM-as-a-Judge 语义忠实度评分，可在配置 `.env` 后运行 `python tools/evaluate_agent_e2e.py --enable-llm-judge --allow-external-api`。
