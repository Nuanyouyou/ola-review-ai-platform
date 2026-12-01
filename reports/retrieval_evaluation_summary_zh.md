# Phase 5.5 RAG 检索质量评估摘要（Public Aggregate Summary）

> **Public Data Notice**：原始逐条检索明细（包含用户评论正文与 `review_id`）保留在本地开发环境，不随公开仓库发布。本摘要保留完整的弱监督评估口径、18 条固定查询集（见 `data/processed/retrieval_eval_queries.json`）在两个 Collection 上的聚合指标及低分风险分析。

## 评估定位与边界

- 本评估属于**弱监督检索评估（Weakly Supervised Retrieval Evaluation）**，用于检验 Chroma 检索层对典型业务问题的召回稳定性。
- **不是人工标注的 Gold Relevance Benchmark**，不可宣称为开放域严格 IR 评测结论。
- `Precision@K`、`Hit@K`、`MRR` 以 `strong_match` 判定为相关；`weak_match` 保留用于误差分析，不计入主相关计数。

## 总体指标（18 条固定查询）

### `ola_all_reviews`（全量 3,578 条评论）

| Query Scope | Query Count | Precision@3 | Precision@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| All Queries | 18 | 0.8889 | 0.9333 | 1.0000 | 0.9630 |
| Suitable Queries | 18 | 0.8889 | 0.9333 | 1.0000 | 0.9630 |

### `ola_negative_reviews`（负面 1,888 条评论）

| Query Scope | Query Count | Precision@3 | Precision@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| All Queries | 18 | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| Suitable Queries | 15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Complaint-only / Negative Subset | 15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## 高分结果解释与风险案例观察

- `ola_negative_reviews` 在 15 条负面适用查询上达到 `1.0000`，源于查询主题（司机取消、退款扣费、登录异常、客服无响应等）与纯负面 collection scope 高度对齐；但对 3 条正向查询（如 `good smooth ride experience`）不适用，因此全量 18 条查询指标降至 `0.8333`。
- 在 `ola_all_reviews` 中，部分查询（如 `q11_good_ride_experience`、`q02_rude_driver_behavior`、`q07_app_not_opening`、`q18_cancellation_booking_failure`）出现 Top-1 极性反转或正负证据混杂，说明纯密集向量检索对情感极性与否定词不够敏感。
- 后续 RAG 总结层（Phase 6 / 6.1 / 6.7.1）因此明确采用 **Top-k 多证据保留 + Mixed Evidence 风险提示**，而非盲信 Top-1 结果。

## 评估局限性

- 相关性判定依赖预设 `expected_sentiment`、关键词与聚类 topic metadata，可能高估字面匹配查询或低估同义语义表达。
- 未引入人工标注相关度或外部 reranker（已记录为后续可迭代方向）。
