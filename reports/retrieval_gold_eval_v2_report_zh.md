# V2.1 RAG 检索架构升级消融实验报告

## 1. 实验目标与口径声明

- **Collection**：`ola_all_reviews`
- **Query 数量**：`3`（首批人工标注子集：`q01_driver_cancelled_ride`、`q02_rude_driver_behavior`、`q03_refund_not_received`，共 19 条人工分级样本；其余未标注候选按 TREC 规范记为 `grade=0`）
- **Reranker 模型**：`cross-encoder/ms-marco-MiniLM-L-6-v2`（Stage-1 `candidate_k=20` -> Stage-2 `top_k=5`）
- **评估口径**：人工标注 Gold Qrels 评估（Human Gold Benchmark）
- **TREC 人工标注候选池规模**：`24` 条唯一 `(query_id, review_id)` 组合

## 2. 四策略总体指标对比（Before vs After）

| Strategy | P@3 | P@5 | Hit@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate | Latency P50 (ms) | Latency P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.2222 | 0.2000 | 0.6667 | 0.3333 | 0.3946 | 0.9333 | 0.0000 | 17.14 | 14320.25 |
| `hybrid` | 0.2222 | 0.3333 | 1.0000 | 0.4000 | 0.4930 | 1.0000 | 0.0000 | 25.91 | 183.73 |
| `hybrid_rerank` | 0.4444 | 0.2667 | 1.0000 | 0.6667 | 0.6284 | 1.0000 | 0.0000 | 188.58 | 214.12 |
| `hybrid_rerank_filter` | 0.4444 | 0.2667 | 1.0000 | 0.6667 | 0.6284 | 1.0000 | 0.0000 | 268.77 | 286.46 |

## 3. 相对 V1.0 Dense Baseline 的变化量（Delta）

| Strategy vs `dense` | Δ P@3 | Δ P@5 | Δ MRR | Δ NDCG@5 | Δ Polarity@5 | Δ Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid` | +0.0000 | +0.1333 | +0.0667 | +0.0984 | +0.0667 | +0.0000 |
| `hybrid_rerank` | +0.2222 | +0.0667 | +0.3334 | +0.2338 | +0.0667 | +0.0000 |
| `hybrid_rerank_filter` | +0.2222 | +0.0667 | +0.3334 | +0.2338 | +0.0667 | +0.0000 |

## 4. 分场景（Category）表现拆解

### v1_baseline_negative

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 3 | 0.2222 | 0.2000 | 0.3333 | 0.3946 | 0.9333 | 0.0000 |
| `hybrid` | 3 | 0.2222 | 0.3333 | 0.4000 | 0.4930 | 1.0000 | 0.0000 |
| `hybrid_rerank` | 3 | 0.4444 | 0.2667 | 0.6667 | 0.6284 | 1.0000 | 0.0000 |
| `hybrid_rerank_filter` | 3 | 0.4444 | 0.2667 | 0.6667 | 0.6284 | 1.0000 | 0.0000 |

## 5. 代表性 Bad Case 修复对比（Dense -> Hybrid + Reranker + Filter）

| Query ID | Query | Dense P@3 / MRR / NDCG@5 | V2.1 Full P@3 / MRR / NDCG@5 | Top-1 Polarity (`dense` -> `v2.1`) |
|---|---|---|---|---|
| `q03_refund_not_received` | refund not received | 0.0000 / 0.0000 / 0.1738 | 0.3333 / 0.5000 / 0.6590 | `negative` -> `negative` |
| `q02_rude_driver_behavior` | rude driver behavior | 0.3333 / 0.5000 / 0.5146 | 0.3333 / 1.0000 / 0.5633 | `negative` -> `negative` |
| `q01_driver_cancelled_ride` | driver cancelled my ride | 0.3333 / 0.5000 / 0.4954 | 0.6667 / 0.5000 / 0.6629 | `negative` -> `negative` |

## 6. 诚实边界与延迟权衡

- Cross-Encoder 精排在 CPU 上会引入额外推理耗时（见上表 P50 / P95），工程上通过 `candidate_k=20` 控制重排规模，并在模型不可用时自动降级回 Stage-1 排序。
- Query 元数据情感过滤采用保守确定性规则：仅当查询明确表达单一情感极性时才注入 `sentiment_label` 过滤；混合或中性查询自动跳过过滤，且过滤后候选不足 `top_k` 时自动回退无过滤检索。
- 本报告基于首批 3 条查询 / 19 条人工标注样本按 TREC `unjudged=0` 口径计算，用于验证人工相关性排序趋势（`NDCG@5: 0.3946 -> 0.6284`，`MRR: 0.3333 -> 0.6667`）；全量 36 查询 / 338 样本人工标注完成后可进一步扩充。
