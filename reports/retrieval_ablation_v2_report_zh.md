# V2.1 RAG 检索架构升级消融实验报告

## 1. 实验目标与口径声明

- **Collection**：`ola_all_reviews`
- **Query 数量**：`36`（涵盖 18 条 V1.0 基线查询 + 18 条 V2.1 词面精确/正向极性敏感/细粒度负向查询）
- **Reranker 模型**：`cross-encoder/ms-marco-MiniLM-L-6-v2`（Stage-1 `candidate_k=20` -> Stage-2 `top_k=5`）
- **评估口径**：36 条扩充结构化弱监督消融评估（非人工 Gold Benchmark；已同步导出 TREC 候选池供人工核验）
- **TREC 人工标注候选池规模**：`338` 条唯一 `(query_id, review_id)` 组合

## 2. 四策略总体指标对比（Before vs After）

| Strategy | P@3 | P@5 | Hit@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate | Latency P50 (ms) | Latency P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.8611 | 0.8722 | 1.0000 | 0.9120 | 0.9086 | 0.8722 | 0.1667 | 17.80 | 21.12 |
| `hybrid` | 0.8796 | 0.8667 | 1.0000 | 0.9074 | 0.9095 | 0.8667 | 0.1667 | 20.63 | 28.99 |
| `hybrid_rerank` | 0.9259 | 0.9278 | 1.0000 | 0.9514 | 0.9503 | 0.9278 | 0.0833 | 116.82 | 179.92 |
| `hybrid_rerank_filter` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 210.13 | 279.73 |

## 3. 相对 V1.0 Dense Baseline 的变化量（Delta）

| Strategy vs `dense` | Δ P@3 | Δ P@5 | Δ MRR | Δ NDCG@5 | Δ Polarity@5 | Δ Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|
| `hybrid` | +0.0185 | -0.0055 | -0.0046 | +0.0009 | -0.0055 | +0.0000 |
| `hybrid_rerank` | +0.0648 | +0.0556 | +0.0394 | +0.0417 | +0.0556 | -0.0834 |
| `hybrid_rerank_filter` | +0.1389 | +0.1278 | +0.0880 | +0.0914 | +0.1278 | -0.1667 |

## 4. 分场景（Category）表现拆解

### v1_baseline_negative

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 15 | 0.9333 | 0.9600 | 1.0000 | 0.9715 | 0.9600 | 0.0000 |
| `hybrid` | 15 | 0.9556 | 0.9733 | 0.9667 | 0.9774 | 0.9733 | 0.0667 |
| `hybrid_rerank` | 15 | 0.9556 | 0.9600 | 0.9667 | 0.9716 | 0.9600 | 0.0667 |
| `hybrid_rerank_filter` | 15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

### v1_baseline_positive

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 3 | 0.5556 | 0.6000 | 0.7778 | 0.7302 | 0.6000 | 0.3333 |
| `hybrid` | 3 | 0.6667 | 0.5333 | 0.7778 | 0.7162 | 0.5333 | 0.3333 |
| `hybrid_rerank` | 3 | 0.5556 | 0.6667 | 0.7500 | 0.7627 | 0.6667 | 0.3333 |
| `hybrid_rerank_filter` | 3 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

### v2_lexical_technical

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 6 | 0.8889 | 0.9000 | 0.9167 | 0.9223 | 0.9000 | 0.1667 |
| `hybrid` | 6 | 0.8889 | 0.9333 | 0.9167 | 0.9385 | 0.9333 | 0.1667 |
| `hybrid_rerank` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `hybrid_rerank_filter` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

### v2_nuanced_negative

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 6 | 1.0000 | 0.9667 | 1.0000 | 0.9854 | 0.9667 | 0.0000 |
| `hybrid` | 6 | 1.0000 | 0.9333 | 1.0000 | 0.9708 | 0.9333 | 0.0000 |
| `hybrid_rerank` | 6 | 1.0000 | 0.9667 | 1.0000 | 0.9854 | 0.9667 | 0.0000 |
| `hybrid_rerank_filter` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

### v2_polarity_positive

| Strategy | Queries | P@3 | P@5 | MRR | NDCG@5 | Polarity@5 | Top-1 Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 6 | 0.6667 | 0.6667 | 0.6667 | 0.7500 | 0.6667 | 0.6667 |
| `hybrid` | 6 | 0.6667 | 0.6333 | 0.7222 | 0.7460 | 0.6333 | 0.5000 |
| `hybrid_rerank` | 6 | 0.8889 | 0.8667 | 0.9167 | 0.9061 | 0.8667 | 0.1667 |
| `hybrid_rerank_filter` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

## 5. 代表性 Bad Case 修复对比（Dense -> Hybrid + Reranker + Filter）

| Query ID | Query | Dense P@3 / MRR / NDCG@5 | V2.1 Full P@3 / MRR / NDCG@5 | Top-1 Polarity (`dense` -> `v2.1`) |
|---|---|---|---|---|
| `q11_good_ride_experience` | good ride experience | 0.3333 / 0.3333 / 0.6312 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `positive` |
| `q25_good_smooth_ride_experience` | good smooth ride experience | 0.3333 / 0.5000 / 0.6608 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `positive` |
| `q24_cancellation_fee_old_ride` | cancellation fee charged unfairly for cancelled ride | 0.6667 / 0.5000 / 0.6765 | 1.0000 / 1.0000 / 1.0000 | `positive` -> `negative` |
| `q27_helpful_polite_driver` | helpful polite driver nice trip | 0.6667 / 0.5000 / 0.6864 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `positive` |
| `q29_clean_safe_comfortable_ride` | clean cab safe comfortable ride | 0.6667 / 0.5000 / 0.6864 | 1.0000 / 1.0000 / 1.0000 | `neutral` -> `positive` |
| `q30_best_ride_sharing_experience` | best ride sharing experience love ola | 0.6667 / 0.5000 / 0.7739 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `positive` |
| `q13_polite_driver_positive` | polite driver good service | 0.6667 / 1.0000 / 0.6725 | 1.0000 / 1.0000 / 1.0000 | `positive` -> `positive` |
| `q26_reliable_affordable_cab` | reliable affordable cab service | 0.6667 / 1.0000 / 0.7896 | 1.0000 / 1.0000 / 1.0000 | `positive` -> `positive` |
| `q02_rude_driver_behavior` | rude driver behavior | 0.6667 / 1.0000 / 0.8573 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `negative` |
| `q07_app_not_opening` | app not opening error | 0.6667 / 1.0000 / 0.8573 | 1.0000 / 1.0000 / 1.0000 | `negative` -> `negative` |

## 6. 诚实边界与延迟权衡

- Cross-Encoder 精排在 CPU 上会引入额外推理耗时（见上表 P50 / P95），工程上通过 `candidate_k=20` 控制重排规模，并在模型不可用时自动降级回 Stage-1 排序。
- Query 元数据情感过滤采用保守确定性规则：仅当查询明确表达单一情感极性时才注入 `sentiment_label` 过滤；混合或中性查询自动跳过过滤，且过滤后候选不足 `top_k` 时自动回退无过滤检索。
- 当前若未填充 `reports/retrieval_gold_annotation_pool_v2.csv` 的 `human_relevance_grade` 列，上述指标仍属扩充结构化弱监督消融结果；完成人工标注后运行 `python tools/evaluate_gold_qrels.py` 即可生成真正的人工 Gold Benchmark 报告。
