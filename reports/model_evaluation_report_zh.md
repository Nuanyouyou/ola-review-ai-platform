# TF-IDF Baseline 模型评估报告（中文）

## 阶段范围

本阶段只完成 TF-IDF baseline：使用 TF-IDF 文本特征分别训练 Logistic Regression、Linear SVM 和 Random Forest 三个传统机器学习模型。
本阶段没有实现 Sentence-BERT、DistilBERT、RAG、LLM、Agent 或 Streamlit，也不会把这些能力写成已完成。

## 数据分布

- 清洗后总样本数：3578
- 情感标签分布：negative=1888、neutral=160、positive=1530
- 训练集样本数：2862，分布：negative=1510、neutral=128、positive=1224
- 测试集样本数：716，分布：negative=378、neutral=32、positive=306

## TF-IDF 参数

- ngram_range: (1, 2)
- min_df: 2
- max_df: 0.95
- max_features: 20000
- sublinear_tf: True
- stop_words: english

TF-IDF 只在训练集上 fit，测试集只 transform，避免数据泄漏。

## Balanced 主模型指标

| 模型 | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.8310 | 0.6068 | 0.8346 |
| Linear SVM | 0.8492 | 0.5980 | 0.8400 |
| Random Forest | 0.8450 | 0.6073 | 0.8370 |

## 每类 Precision / Recall / F1

### Logistic Regression

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.8776 | 0.8915 | 0.8845 | 378 |
| neutral | 0.0769 | 0.0938 | 0.0845 | 32 |
| positive | 0.8703 | 0.8333 | 0.8514 | 306 |

### Linear SVM

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.8886 | 0.8862 | 0.8874 | 378 |
| neutral | 0.0625 | 0.0312 | 0.0417 | 32 |
| positive | 0.8421 | 0.8889 | 0.8649 | 306 |

### Random Forest

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.8936 | 0.8889 | 0.8912 | 378 |
| neutral | 0.1176 | 0.0625 | 0.0816 | 32 |
| positive | 0.8266 | 0.8725 | 0.8490 | 306 |

## class_weight="balanced" 与 unweighted 对比

balanced 模型是主模型，unweighted 模型只用于对照分析，不保存为最佳模型。下表为 balanced 减去 unweighted 的差值：

| 模型 | neutral recall 变化 | negative precision 变化 | positive precision 变化 | Accuracy 变化 | Macro F1 变化 | Weighted F1 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0938 | 0.0085 | -0.0039 | -0.0391 | 0.0138 | -0.0161 |
| Linear SVM | 0.0000 | 0.0075 | 0.0031 | -0.0070 | -0.0040 | -0.0013 |
| Random Forest | 0.0625 | 0.0065 | -0.0006 | -0.0084 | 0.0242 | -0.0001 |

如果 neutral recall 变化为正，说明 class_weight="balanced" 对 neutral recall 有帮助；如果 Accuracy 或 Weighted F1 变化为负，说明这种帮助伴随整体性能权衡。

## 最佳模型选择

最佳模型按 Macro F1 选择，因此当前最佳模型是 Random Forest，Macro F1=0.6073，Accuracy=0.8450，Weighted F1=0.8370。
选择 Macro F1 而不是 Accuracy，是因为 neutral 类样本很少，Accuracy 容易被 negative 和 positive 这两个大类主导。
Random Forest 虽然 Macro F1 最高，但和 Logistic Regression 的差距很小，不能夸大这个优势；更合理的表述是 Random Forest 在当前 split 下略高。

## neutral 类表现说明

neutral 类只有 160 条样本，测试集中只有 32 条，而且 rating=3 的语义本身比较模糊：它可能表示中立、勉强能用、轻微不满或正负混合。
因此 neutral recall/F1 低是预期问题，不应该隐藏，也不应该简单解释为模型失败。

## 后续建议

后续可以继续做 Sentence-BERT embedding、DistilBERT fine-tuning 和 negative vs positive 二分类对照实验。
其中二分类实验可以帮助判断 neutral 类是否是三分类任务的主要瓶颈。
