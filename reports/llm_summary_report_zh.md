# Phase 6 Grounded RAG Summary Layer 报告（Public Sanitized Version）

> **Public Data Notice**：本公开版本保留完整的 Grounded Summary 架构演进（Phase 6 / 6.1 / 6.5 / 6.6 / 6.7 / 6.7.1）、防幻觉约束规则、风险案例分析与能力边界，移除了逐条原始用户评论正文与行级 `review_id`。在本地重建向量库后，可通过 `src/rag_pipeline.py` 或 Streamlit Dashboard 实时生成带完整证据链的总结。

## 设计目标与分层关系

- **Phase 5**：提供 Chroma 向量检索与 `query_reviews()`。
- **Phase 5.5**：发现纯向量检索在部分查询上存在 Top-1 排序风险与正负证据混合，要求总结层保留 Top-k 多条证据。
- **Phase 6**：构建证据受限总结层（`src/llm_summarizer.py`、`src/rag_pipeline.py`），确保输出强绑定检索证据并透传 `limitations`、`warnings` 与 `grounding_checks`。

## 核心机制演进

### 1. 默认安全模式（Mock Mode，Phase 6 & 6.1）
- 默认 `generation_mode="mock"`：不读取 API Key、不联网、不调用外部 LLM。
- Phase 6.1 修复了混合证据场景下的语气偏差：先统计 Top-k 证据情感分布，按主导情感选择“主要抱怨点 / 体验亮点 / 正负混合提示”，避免正向查询因混入少量负面评论而被误判为纯投诉。
- 明确边界：Mock Mode 属于规则化模板总结，不可包装为真实外部 LLM 推理结果。

### 2. 可选 OpenAI-compatible API Mode（Phase 6.5）
- 支持通过 `.env` 配置 OpenAI-compatible 接口（如 DeepSeek），API 模式默认关闭，在 Dashboard 中需要用户**显式勾选确认**才会发起外部请求。
- 要求模型返回严格结构化 JSON；若 JSON 解析失败或请求异常，自动记录 `warnings` 并安全降级至 Mock Mode。
- Grounding Guard 严格校验 `evidence_used.review_id` 必须属于本次 `retrieved_reviews` 集合，阻断凭空编造引用 ID。

### 3. 工程质量护栏与小样例真实 API 验证（Phase 6.6 / 6.7 / 6.7.1）
- **Phase 6.6**：建立轻量级规则质量护栏（`src/evaluate_summary_quality.py`），检查 citation validity、schema consistency、高风险无证据夸大词、empty evidence 降级与 mixed evidence 提示覆盖率。详见 `reports/summary_quality_evaluation_report_zh.md`。
- **Phase 6.7 & 6.7.1**：使用 DeepSeek OpenAI-compatible API 对 3 条固定查询执行真实外部 API 冒烟验证，并通过 Prompt Guard 修订将 `mixed_evidence_warning_coverage` 从 `0.5000` 提升至 `1.0000`。详见 `reports/real_api_summary_validation_summary_zh.md`。

## Grounding 约束规则

1. 只能基于本次检索到的 `retrieved_reviews` 回答，严禁编造评论、全量占比、因果结论或业务数字。
2. 若证据不足或为空，必须在 `limitations` / `warnings` 中明确说明无法判断。
3. 涉及数量表述时，仅限“本次检索到的 top-k 评论中”。
4. 当检索证据出现正负混合或 Top-1 极性与查询意图冲突时，必须显式提示 `mixed evidence` 与排序风险。

## 风险案例与当前局限

- Phase 5.5 识别的排序敏感查询（如 `good smooth ride experience`、`refund payment issue extra charge`）在混合情感全量库中仍可能召回冲突极性评论；系统通过多证据并列展示与风险提示降低误导风险，但根因改善需引入 reranker、hybrid search 或 metadata filtering。
- 本层聚焦单轮证据受限总结，本身不包含多轮对话记忆、自动规划循环或 LangChain/LangGraph 编排。
