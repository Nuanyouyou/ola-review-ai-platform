# Phase 6.6 RAG Summary 质量评估 / Hallucination Guard 报告

## Phase 6.6 目标

本阶段在 Phase 6 grounded summary layer 和 Phase 6.5 OpenAI-compatible API mode 之上，增加轻量、可复现、可测试的工程化 summary quality evaluation。它检查 summary 是否保持 evidence-grounded、是否引用非法 review_id、是否出现高风险无证据表达，以及 fake-client API path / fallback 字段是否透明。

重要边界：本评估不是人工标注 gold benchmark，也不是完整 hallucination evaluation 研究。

## 与 Phase 6 / 6.5 的关系

- Phase 6 生成基于真实 retrieved reviews 的 grounded summary。
- Phase 6.5 增加可选 OpenAI-compatible API mode，并用 fake client 测试 API code path。
- Phase 6.6 只读取既有 summary examples 做工程 guard，不重新生成 examples，不真实调用外部 API。

## 输入文件说明

- `reports/rag_summary_examples.json`
- `reports/api_summary_examples.json`

## 检查规则说明

- Evidence citation validity：`evidence_used.review_id` 必须来自同一条 example 的 `retrieved_reviews.review_id`。
- Schema consistency：检查 query、generation_mode、generated_summary、evidence_used、limitations、warnings、grounding_checks。
- Unsupported claim guard：用英文/中文风险词扫描 generated_summary。
- Empty evidence behavior：无 retrieved reviews 时不能生成强业务结论，且需要 limitations / warnings。
- API / fake-client fallback：统计 api_called、external_api_called、fallback_to_mock、parse_error、invalid_evidence_ids。
- Mixed evidence risk：识别正负 evidence 混合、positive query 召回 negative top-1 等排序风险。
- Grounding checks completeness：检查 grounding_checks 的核心字段是否齐全；旧 example 缺字段时 evaluator 会容错并记录。

## 指标定义

- `citation_validity_rate`：citation 全部有效的 example 比例。
- `schema_consistency_rate`：核心字段齐全的 example 比例。
- `unsupported_claim_rate`：generated_summary 出现高风险无证据表达的 example 比例。
- `empty_evidence_pass_rate`：空 evidence case 中通过边界检查的比例。
- `mixed_evidence_warning_coverage`：mixed evidence case 中明确提示证据混合或排序风险的比例。

## Overall Metrics

- total_examples: 7
- citation_validity_rate: 1.0000
- invalid_evidence_id_count: 0
- examples_with_invalid_evidence_id: 0
- schema_consistency_rate: 1.0000
- unsupported_claim_case_count: 0
- unsupported_claim_rate: 0.0000
- empty_evidence_case_count: 0
- empty_evidence_pass_rate: 1.0000
- fallback_case_count: 0
- parse_error_case_count: 0
- api_called_case_count: 2
- mixed_evidence_case_count: 4
- mixed_evidence_warning_coverage: 0.7500
- positive_query_ranking_risk_cases: 1

## Per-example 检查结果

### driver cancelled my ride

- source_file: `reports/rag_summary_examples.json`
- generation_mode: `mock`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 否
- mixed_warning_present: 是
- api_called: 否
- external_api_called: 否

### refund payment issue extra charge

- source_file: `reports/rag_summary_examples.json`
- generation_mode: `mock`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 是
- mixed_warning_present: 是
- api_called: 否
- external_api_called: 否

### app login not working booking issue

- source_file: `reports/rag_summary_examples.json`
- generation_mode: `mock`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 是
- mixed_warning_present: 是
- api_called: 否
- external_api_called: 否

### customer support no response

- source_file: `reports/rag_summary_examples.json`
- generation_mode: `mock`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 否
- mixed_warning_present: 是
- api_called: 否
- external_api_called: 否

### good smooth ride experience

- source_file: `reports/rag_summary_examples.json`
- generation_mode: `mock`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 是
- mixed_warning_present: 是
- api_called: 否
- external_api_called: 否

### driver cancelled my ride

- source_file: `reports/api_summary_examples.json`
- generation_mode: `api`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 否
- mixed_warning_present: 否
- api_called: 是
- external_api_called: 否

### refund payment issue extra charge

- source_file: `reports/api_summary_examples.json`
- generation_mode: `api`
- citation_valid: 是
- invalid_evidence_ids: []
- schema_passed: 是
- unsupported_claim: 否
- mixed_evidence: 是
- mixed_warning_present: 否
- api_called: 是
- external_api_called: 否

## 成功案例

- `driver cancelled my ride`：citation、schema 和 unsupported claim guard 均通过。
- `refund payment issue extra charge`：citation、schema 和 unsupported claim guard 均通过。
- `app login not working booking issue`：citation、schema 和 unsupported claim guard 均通过。

## 风险案例

- `refund payment issue extra charge`：mixed evidence without explicit warning

## Unsupported Claim 规则的局限

本阶段只做规则检查，可能误报或漏报。它能发现 `all users`、`most users`、`占比`、`百分比` 等高风险表达，但不能完成语义级 hallucination detection。limitations / warnings 中的边界提醒，例如“不能代表所有用户”，会被归为 cautionary_or_limitation_mention，而不是 hallucination。

## Mixed Evidence 风险说明

mixed evidence 本身不是失败。真正需要关注的是 summary 是否提示 evidence mixed / ranking risk / 证据混合 / 排序不佳。如果 positive query 的 top-1 是 negative evidence，后续 summary 应保留多条证据并提示排序风险。

## API / Fake-client Fallback 检查

`api_called=true` 且 `external_api_called=false` 表示 API code path 或 fake client 被调用，不代表真实外部 API 请求。本阶段没有真实调用外部 API，也没有验证真实外部 LLM 服务质量。

## 明确边界

- 当前不是人工标注 gold benchmark。
- 当前不是完整 hallucination evaluation。
- 当前不是 Agent。
- 当前不是 Streamlit Dashboard。
- 当前没有进入 Phase 7。

## 后续 Phase 6.7 / Phase 7 建议

- Phase 6.7 可加入更完整的 hallucination guard，例如人工抽样、claim-to-evidence 对齐、LLM-as-judge 的离线对照，但必须清楚标注评估口径。
- Phase 7 如果进入 Dashboard，应展示 retrieved evidence、summary、limitations 和 guard 结果，避免把 summary 单独包装成无证据业务结论。
