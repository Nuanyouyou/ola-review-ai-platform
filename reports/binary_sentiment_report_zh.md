# Phase 3.6 Negative vs Positive 二分类对照实验报告

## 阶段范围

本阶段只做 negative vs positive 二分类对照实验，没有实现 RAG、LLM、Agent、Streamlit、主题聚类或向量数据库。
二分类实验不是替代三分类，而是对照实验：它用于验证 neutral 类是否是三分类任务的主要瓶颈。

## 数据处理

实验从已清洗的三分类数据 `data/processed/ola_reviews_labeled.csv` 读取评论，过滤掉 `sentiment_label == "neutral"` 的样本，只保留 negative 和 positive。
去掉 neutral 后，标签边界更清晰：negative 更接近明确不满，positive 更接近明确满意。
- 原始清洗数据行数：3578
- 移除 neutral 行数：160
- 二分类样本数：3418
- 二分类标签分布：{'negative': 1888, 'positive': 1530}

## Split 设置

- test_size: 0.2
- stratified: True
- random_state: 42
- label_order: negative, positive
- 训练集：2734，分布：{'negative': 1510, 'positive': 1224}
- 测试集：684，分布：{'negative': 378, 'positive': 306}

## TF-IDF 参数

- ngram_range: (1, 2)
- min_df: 2
- max_df: 0.95
- max_features: 20000
- sublinear_tf: True
- stop_words: english

TF-IDF 只在训练集上 fit，测试集只 transform，避免数据泄漏。

## 二分类模型指标

| 模型 | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9225 | 0.9215 | 0.9225 |
| TF-IDF + Linear SVM | 0.9035 | 0.9028 | 0.9037 |
| TF-IDF + Random Forest | 0.9006 | 0.8998 | 0.9007 |

## 每类 Precision / Recall / F1

### TF-IDF + Logistic Regression

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.9243 | 0.9365 | 0.9304 | 378 |
| positive | 0.9203 | 0.9052 | 0.9127 | 306 |

### TF-IDF + Linear SVM

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.9286 | 0.8942 | 0.9111 | 378 |
| positive | 0.8750 | 0.9150 | 0.8946 | 306 |

### TF-IDF + Random Forest

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.9235 | 0.8942 | 0.9086 | 378 |
| positive | 0.8742 | 0.9085 | 0.8910 | 306 |

## 最佳模型

最佳二分类模型按 Macro F1 选择：TF-IDF + Logistic Regression，Macro F1=0.9215，Accuracy=0.9225，Weighted F1=0.9225。

## 与三分类实验对比

| 对比对象 | Accuracy 变化 | Macro F1 变化 | Weighted F1 变化 | negative F1 变化 | positive F1 变化 |
|---|---:|---:|---:|---:|---:|
| Random Forest three-class | 0.0775 | 0.3142 | 0.0855 | 0.0391 | 0.0637 |
| MiniLM embedding + LR three-class | 0.1027 | 0.3052 | 0.0802 | 0.0502 | 0.0392 |
| DistilBERT three-class | 0.0678 | 0.2731 | 0.0615 | 0.0357 | 0.0199 |

二分类相比三分类的主要提升来自标签边界变清晰：模型不再需要判断 rating=3 这种语义模糊、样本很少的 neutral 类。
如果二分类表现明显提升，说明 neutral 类确实是三分类任务的主要瓶颈；本次结果应结合 Macro F1、negative/positive F1 和三分类 neutral 表现一起解释。
- 本次是否支持 neutral 是主要瓶颈之一：是

## 业务解释

三分类仍适合做业务全量分析，因为它保留了用户评价中间地带，便于观察轻微不满、混合评价和模糊态度。
二分类适合做更稳定的满意/不满意识别，例如快速区分明确投诉和明确好评，用于告警、抽样复核或高置信度运营看板。

## 后续建议

建议下一阶段可以进入 Phase 4：负面评论主题聚类。进入前应继续保持真实性原则，只对 negative 评论做真实可复现的主题分析，不要提前编造主题占比。
