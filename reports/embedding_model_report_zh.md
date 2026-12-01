# Phase 3 MiniLM Embedding 分类报告

## 阶段范围

本阶段实现的是 Sentence-BERT / MiniLM embedding-based classification，不是 fine-tuning。
具体做法是先用 MiniLM 生成评论向量，再训练 Logistic Regression 分类器；没有训练 Transformer 分类头。

## Embedding 设置

- embedding_model_name: sentence-transformers/all-MiniLM-L6-v2
- normalize_embeddings: True
- batch_size: 32
- label_order: negative, neutral, positive

## Split 一致性

本实验使用与 Phase 2 相同的已清洗数据顺序、80/20 stratified split、random_state=42 和标签列，因此 train/test 样本划分可复现并与 TF-IDF baseline 对齐。
- 训练集：2862，分布：{'negative': 1510, 'neutral': 128, 'positive': 1224}
- 测试集：716，分布：{'negative': 378, 'neutral': 32, 'positive': 306}

## MiniLM + Logistic Regression 指标

- Accuracy: 0.8198
- Macro F1: 0.6163
- Weighted F1: 0.8422

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.9073 | 0.8545 | 0.8801 | 378 |
| neutral | 0.0685 | 0.1562 | 0.0952 | 32 |
| positive | 0.9024 | 0.8464 | 0.8735 | 306 |

## 与最佳 TF-IDF baseline 对比

当前最佳 TF-IDF baseline 是 Random Forest，Macro F1=0.6073，Weighted F1=0.8370。

| 指标 | MiniLM + LR 相对最佳 TF-IDF 的变化 |
|---|---:|
| Accuracy | -0.0251 |
| Macro F1 | 0.0090 |
| Weighted F1 | 0.0052 |
| neutral recall | 0.0938 |
| negative precision | 0.0137 |
| positive precision | 0.0758 |
| negative F1 | -0.0111 |
| positive F1 | 0.0246 |

- Macro F1 是否提升：是
- Weighted F1 是否提升：是
- neutral recall 是否改善：是

## 成本收益分析

MiniLM embedding 需要下载/加载 Transformer 模型，并额外生成和保存 embedding，因此计算成本、存储成本和环境依赖都高于 TF-IDF。
如果 MiniLM + LR 没有明显超过 TF-IDF baseline，说明在当前小数据集上，语义 embedding 的收益有限，传统 TF-IDF 仍然是很强且更便宜的 baseline。

## neutral 类说明

neutral 类样本少，测试集中只有 32 条，并且 rating=3 的语义模糊，可能表示中立、轻微不满或正负混合。
因此 neutral recall/F1 低是预期风险；如果 MiniLM 没有显著改善 neutral 类，也应如实报告，而不是包装成模型成功。

## 下一步建议

可以考虑进入 Phase 3.5 做 DistilBERT fine-tuning，但只有在明确需要比较 fine-tuning 成本收益时再做；本阶段不实现它。
