# Phase 5 RAG 检索层报告（Public Sanitized Version）

> **Public Data Notice**：本公开版本已将本地绝对路径替换为项目相对路径，并移除了逐条原始用户评论正文与行级 `review_id`。在本地提供数据并运行 `python src/build_vectorstore.py` 后可重建 Chroma 向量库并执行实时语义检索。

## 阶段范围

Phase 5 构建本地 Chroma 向量数据库与评论语义检索层（`src/build_vectorstore.py`、`src/rag_engine.py`），负责基于用户查询召回真实评论证据及结构化 metadata，本身不进行答案生成。

## 数据来源与 Collection 设计

- `persist_directory`：`vectorstore/chroma`（本地构建，不随公开仓库上传）
- `embedding_model_name`：`sentence-transformers/all-MiniLM-L6-v2`
- `normalize_embeddings`：`True`

### `ola_all_reviews`

- `data_source`：`data/processed/ola_reviews_labeled.csv`
- `document_count`：`3,578`
- `metadata_fields`：`review_id`, `rating`, `sentiment_label`, `review_date`, `country_code`, `appVersion`, `thumbs_up`, `topic_id`, `topic_name`
- 说明：已为其中 1,888 条 negative 评论关联 Phase 4 聚类得到的 topic metadata。

### `ola_negative_reviews`

- `data_source`：`data/processed/negative_reviews_with_topics.csv`
- `document_count`：`1,888`
- `metadata_fields`：`review_id`, `rating`, `sentiment_label`, `review_date`, `country_code`, `appVersion`, `thumbs_up`, `topic_id`, `topic_name`

## 验证过的典型查询场景（聚合概览）

在本地 Chroma 向量库上对 5 类核心业务查询（`driver cancelled ride`、`refund payment issue`、`app login not working`、`customer support problem`、`extra fare charged`）执行 Top-k 召回验证，均稳定召回对应投诉主题（如 `Topic 1: ride / driver / drivers`、`Topic 0: service / bad / customer`、`Topic 4: app / working / login`）。详细量化评估见 `reports/retrieval_evaluation_summary_zh.md`。

## 检索局限性

- 仅执行密集向量相似度召回，不独立判断召回证据是否足以支撑最终业务结论。
- 评论中包含短文本、拼写错误、中英/印地语混合噪声，可能影响向量相似度排序。
- topic metadata 来自 Phase 4 无监督探索性聚类，并非人工标注的业务分类标准。
