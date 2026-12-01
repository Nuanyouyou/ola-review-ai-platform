# Phase 4 负面评论主题聚类报告（Public Sanitized Version）

> **Public Data Notice**：为保护用户评论隐私与数据再发布边界，本公开版本保留完整的方法说明、K 值选择指标、7 个负面主题聚合占比与关键词表，移除了原始评论正文与行级 `review_id`。在本地提供合法数据集并运行 `python src/topic_clustering.py` 后可完整复现代表性评论。

## 阶段范围

本阶段对清洗后的 1,888 条负面评论进行真实无监督聚类分析。主题名称自动衍生自各 cluster 的 TF-IDF 关键词（`Topic id: keyword / keyword`），属于探索性分析结果，不等同于人工标注的 gold taxonomy。

## 数据与方法

- 输入数据：`data/processed/ola_reviews_labeled.csv`（本地生成，不随公开仓库分发）
- negative 评论数量：1,888
- embedding_model_name：`sentence-transformers/all-MiniLM-L6-v2`
- normalize_embeddings：`True`
- clustering_method：`KMeans`
- random_state：`42`
- k_range：`[4, 5, 6, 7, 8]`

关键词通过对每个 cluster 聚合文本提取 TF-IDF 特征得到；在本地完整运行模式下，代表性评论按距离 cluster centroid 最近原则选取。

## k 选择

| k | Silhouette Score | Inertia |
|---:|---:|---:|
| 4 | 0.1119 | 1200.1632 |
| 5 | 0.1180 | 1177.7306 |
| 6 | 0.1081 | 1159.8969 |
| 7 | 0.1201 | 1142.5491 |
| 8 | 0.0790 | 1126.9072 |

最终选择 `k = 7`，因为它在候选范围 `[4, 8]` 中取得最高 Silhouette Score（`0.1201`）。

## 主题汇总

| Topic | Share | Size | Top Keywords |
|---|---:|---:|---|
| Topic 0: service / bad / customer | 0.1075 | 203 | service, bad, customer, worst, worst service, bad service, company, money |
| Topic 1: ride / driver / drivers | 0.2574 | 486 | ride, driver, drivers, cancel, cab, time, service, cancelled |
| Topic 2: noisy / mixed-language complaints *(raw cluster: Hindi/Hinglish tokens)* | 0.0477 | 90 | hai, ghatiya, nahi, hi, ka, ola *(plus raw encoding-noise tokens)* |
| Topic 3: ola / driver / ride | 0.2569 | 485 | ola, driver, ride, drivers, service, app, worst, money |
| Topic 4: app / working / login | 0.1112 | 210 | app, working, login, blocked, able, unable, account, gps |
| Topic 5: app / worst app / worst | 0.1472 | 278 | app, worst app, worst, ride, bad, use, waste, time |
| Topic 6: bad / worst / good | 0.0720 | 136 | bad, worst, good, experience, bad experience, worst experience, waste, time |

> 说明：Dashboard 展示层对 Topic 2 做了 display-only 规范化显示为 `Topic 2: noisy / mixed-language complaints`，以清晰标识混合语言/编码噪声簇，不篡改底层聚类结果。

## 局限性与边界

- KMeans 会强制每条负面评论归入某个 cluster，边界模糊的评论可能落入相近主题。
- 关键词主题名称适合作为可复现的探索起点，不应直接当作最终人工业务标签体系。
- 本公开报告移除了逐条代表性评论文本与 `review_id`；如需查看具体评论证据，请在本地重建预处理与聚类产物。
