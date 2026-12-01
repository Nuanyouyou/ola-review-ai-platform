# Phase 3.5 DistilBERT Fine-tuning 报告

## 阶段范围

本阶段实现的是 DistilBERT true fine-tuning，不是 Sentence-BERT embedding。
具体做法是使用 AutoTokenizer 和 AutoModelForSequenceClassification 训练三分类分类头，并反向传播更新 DistilBERT 参数。
本阶段没有实现 RAG、LLM、Agent、Streamlit、主题聚类或二分类实验。

## 训练配置

- model_name: distilbert-base-uncased
- max_length: 128
- epochs: 2
- train_batch_size: 8
- eval_batch_size: 16
- learning_rate: 2e-05
- weight_decay: 0.01
- use_class_weights: True
- random_state: 42
- device: cpu
- training_seconds: 626.8338

## Split 一致性

本实验使用与 Phase 2 / Phase 3 相同的已清洗数据顺序、80/20 stratified split、random_state=42 和固定标签顺序。
- 训练集分布：{'negative': 1510, 'neutral': 128, 'positive': 1224}
- 测试集分布：{'negative': 378, 'neutral': 32, 'positive': 306}

## DistilBERT 指标

- Accuracy: 0.8547
- Macro F1: 0.6485
- Weighted F1: 0.8609

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.9263 | 0.8651 | 0.8947 | 378 |
| neutral | 0.1364 | 0.1875 | 0.1579 | 32 |
| positive | 0.8746 | 0.9118 | 0.8928 | 306 |

## 与已有模型对比

### 对比 TF-IDF Random Forest baseline

- Accuracy 变化：0.0098
- Macro F1 变化：0.0412
- Weighted F1 变化：0.0239
- neutral recall 变化：0.1250

### 对比 MiniLM embedding + LR

- Accuracy 变化：0.0349
- Macro F1 变化：0.0322
- Weighted F1 变化：0.0187
- neutral recall 变化：0.0312

- 是否超过 TF-IDF baseline（按 Macro F1）：是
- 是否超过 MiniLM embedding + LR（按 Macro F1）：是
- neutral recall 是否较 TF-IDF 改善：是
- neutral recall 是否较 MiniLM 改善：是

## neutral 类与成本收益说明

neutral 类样本少，测试集中只有 32 条；rating=3 的语义也比较模糊，可能表示中立、轻微不满或正负混合。
因此即使进行 DistilBERT true fine-tuning，neutral recall/F1 也不一定明显改善。
如果 DistilBERT 没有显著超过 TF-IDF 或 MiniLM，合理解释是小数据集、类别不平衡和标签语义模糊限制了模型上限；不能把结果包装成一定优于 baseline。

## 下一步建议

建议进入 Phase 3.6 做 negative vs positive 二分类对照实验，用来验证 neutral 类是否是三分类任务的主要瓶颈。
