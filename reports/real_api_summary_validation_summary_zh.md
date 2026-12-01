# Phase 6.7 真实外部 LLM API 小样例冒烟验证摘要（Public Sanitized Summary）

> **Public Data Notice**：本摘要基于本地 DeepSeek OpenAI-compatible API 的 3 条固定查询冒烟验证结果整理，移除了逐条原始评论正文与行级 `review_id`。报告不包含任何 API Key、前缀、长度、请求头或 `.env` 内容。

## 验证定位与范围

- **Phase 6.7**：在 Phase 6.5（OpenAI-compatible API Mode）与 Phase 6.6（Summary Quality Guard）之上，执行 3 条固定查询的真实外部 API 端到端冒烟验证（Smoke Validation）。
- **Phase 6.7.1（Prompt Guard 修订）**：仅收紧 API 侧 Prompt，要求在检索证据出现正负混合或 Top-1 极性与查询意图冲突时，在 `warnings` 或 `limitations` 中明确提示 mixed evidence 与排序风险。

## 非敏感配置与连通性预检

- `provider`: `deepseek`（OpenAI-compatible 接口）
- `model`: `deepseek-v4-pro`
- `temperature`: `0.0`
- `timeout_seconds`: `30.0`
- `max_retries`: `2`
- `models_check_success`: `True`（`configured_model_available = True`）
- `can_run_examples`: `True`

## 3 条固定验证查询与 Grounding 护栏结果

| # | Query | Collection | Top-k | Mode | External API Called | Citation Valid | Parse Error / Fallback | Unsupported Claim | Mixed Evidence | Mixed Warning Present |
|---:|---|---|---:|---|---|---|---|---|---|---|
| 1 | `driver cancelled my ride` | `ola_all_reviews` | 5 | `api` | `True` | `True` | `False / False` | `False` | `False` | `False` *(纯负面证据)* |
| 2 | `refund payment issue extra charge` | `ola_all_reviews` | 5 | `api` | `True` | `True` | `False / False` | `False` | `True` | `True` *(Phase 6.7.1 修复)* |
| 3 | `good smooth ride experience` | `ola_all_reviews` | 5 | `api` | `True` | `True` | `False / False` | `False` | `True` | `True` |

## 总体 Quality Guard 指标（Phase 6.7.1 修订后）

- `total_examples`: `3`
- `citation_validity_rate`: `1.0000`（`invalid_evidence_id_count = 0`）
- `schema_consistency_rate`: `1.0000`
- `unsupported_claim_rate`: `0.0000`（`unsupported_claim_case_count = 0`）
- `fallback_case_count`: `0`
- `parse_error_case_count`: `0`
- `mixed_evidence_case_count`: `2`
- `mixed_evidence_warning_coverage`: `1.0000`（较修订前 `0.5000` 提升至 `1.0000`）
- `positive_query_ranking_risk_cases`: `1`（查询 3 Top-1 为负面评论，模型已在 warnings 中显式提示谨慎解释）

## 严格边界声明

- 本结果仅为 **3 条固定查询的小样例真实 API 冒烟验证（Smoke Validation）**，**不是**大规模人工评测、完整 hallucination benchmark 或开放域 RAG benchmark。
- 公开仓库不附带 `.env` 或任何 API 凭据；如需在本地复现真实 API 调用，请参考 `.env.example` 自行配置密钥并在 Dashboard 中显式开启 API 确认开关。
