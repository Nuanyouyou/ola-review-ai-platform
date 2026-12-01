from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

APP_DIR = ROOT_DIR / "app"
SRC_DIR = ROOT_DIR / "src"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
VECTORSTORE_DIR = ROOT_DIR / "vectorstore"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
REFERENCE_DIR = ROOT_DIR / "reference"

RAW_DATA_PATH = RAW_DATA_DIR / "OlaCustomerReviews.csv"
LABELED_DATA_PATH = PROCESSED_DATA_DIR / "ola_reviews_labeled.csv"
PREPROCESSING_SUMMARY_PATH = PROCESSED_DATA_DIR / "preprocessing_summary.json"

BEST_MODEL_PATH = MODELS_DIR / "best_sentiment_model.pkl"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"
MODEL_EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"
MODEL_EVALUATION_REPORT_ZH_PATH = REPORTS_DIR / "model_evaluation_report_zh.md"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_BERT_LR_MODEL_PATH = MODELS_DIR / "sentence_bert_logistic_regression.pkl"
EMBEDDINGS_TRAIN_MINILM_PATH = PROCESSED_DATA_DIR / "embeddings_train_minilm.npy"
EMBEDDINGS_TEST_MINILM_PATH = PROCESSED_DATA_DIR / "embeddings_test_minilm.npy"
EMBEDDING_SPLIT_METADATA_PATH = PROCESSED_DATA_DIR / "embedding_split_metadata.json"
EMBEDDING_MODEL_REPORT_ZH_PATH = REPORTS_DIR / "embedding_model_report_zh.md"
SENTENCE_BERT_CONFUSION_MATRIX_PATH = FIGURES_DIR / "confusion_matrix_sentence_bert_lr.png"
MODEL_COMPARISON_WITH_EMBEDDING_PATH = FIGURES_DIR / "model_comparison_with_embedding.png"

DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
DISTILBERT_MODEL_DIR = MODELS_DIR / "distilbert"
DISTILBERT_REPORT_ZH_PATH = REPORTS_DIR / "distilbert_finetuning_report_zh.md"
DISTILBERT_CONFUSION_MATRIX_PATH = FIGURES_DIR / "confusion_matrix_distilbert.png"
MODEL_COMPARISON_WITH_DISTILBERT_PATH = FIGURES_DIR / "model_comparison_with_distilbert.png"

BINARY_LABEL_ORDER = ["negative", "positive"]
BINARY_SENTIMENT_REPORT_ZH_PATH = REPORTS_DIR / "binary_sentiment_report_zh.md"
BINARY_MODEL_COMPARISON_PATH = FIGURES_DIR / "model_comparison_binary_sentiment.png"
BINARY_CONFUSION_MATRIX_PATHS = {
    "tfidf_logistic_regression": FIGURES_DIR / "confusion_matrix_binary_tfidf_lr.png",
    "tfidf_linear_svm": FIGURES_DIR / "confusion_matrix_binary_tfidf_linear_svm.png",
    "tfidf_random_forest": FIGURES_DIR / "confusion_matrix_binary_tfidf_random_forest.png",
}

NEGATIVE_REVIEWS_WITH_TOPICS_PATH = PROCESSED_DATA_DIR / "negative_reviews_with_topics.csv"
TOPIC_SUMMARY_PATH = PROCESSED_DATA_DIR / "topic_summary.csv"
NEGATIVE_REVIEW_EMBEDDINGS_MINILM_PATH = PROCESSED_DATA_DIR / "negative_review_embeddings_minilm.npy"
TOPIC_CLUSTERING_REPORT_ZH_PATH = REPORTS_DIR / "topic_clustering_report_zh.md"
NEGATIVE_TOPIC_DISTRIBUTION_PATH = FIGURES_DIR / "negative_topic_distribution.png"
TOPIC_KEYWORDS_PATH = FIGURES_DIR / "topic_keywords.png"

CHROMA_DIR = VECTORSTORE_DIR / "chroma"
ALL_REVIEW_EMBEDDINGS_MINILM_PATH = PROCESSED_DATA_DIR / "all_review_embeddings_minilm.npy"
RAG_RETRIEVAL_REPORT_ZH_PATH = REPORTS_DIR / "rag_retrieval_report_zh.md"
RETRIEVAL_EVAL_QUERIES_PATH = PROCESSED_DATA_DIR / "retrieval_eval_queries.json"
RETRIEVAL_EVALUATION_REPORT_ZH_PATH = REPORTS_DIR / "retrieval_evaluation_report_zh.md"
RETRIEVAL_EVALUATION_RESULTS_JSON_PATH = REPORTS_DIR / "retrieval_evaluation_results.json"
RETRIEVAL_EVALUATION_RESULTS_CSV_PATH = REPORTS_DIR / "retrieval_evaluation_results.csv"
RAG_SUMMARY_EXAMPLES_JSON_PATH = REPORTS_DIR / "rag_summary_examples.json"
API_SUMMARY_EXAMPLES_JSON_PATH = REPORTS_DIR / "api_summary_examples.json"
LLM_SUMMARY_REPORT_ZH_PATH = REPORTS_DIR / "llm_summary_report_zh.md"
SUMMARY_QUALITY_EVALUATION_RESULTS_JSON_PATH = REPORTS_DIR / "summary_quality_evaluation_results.json"
SUMMARY_QUALITY_EVALUATION_REPORT_ZH_PATH = REPORTS_DIR / "summary_quality_evaluation_report_zh.md"
REAL_API_SUMMARY_EXAMPLES_JSON_PATH = REPORTS_DIR / "real_api_summary_examples.json"
REAL_API_SUMMARY_VALIDATION_REPORT_ZH_PATH = REPORTS_DIR / "real_api_summary_validation_report_zh.md"
HF_CACHE_DIR = ROOT_DIR / ".cache" / "huggingface"

LLM_PROVIDER_ENV = "LLM_PROVIDER"
LLM_API_KEY_ENV = "LLM_API_KEY"
LLM_BASE_URL_ENV = "LLM_BASE_URL"
LLM_MODEL_ENV = "LLM_MODEL"
LLM_TEMPERATURE_ENV = "LLM_TEMPERATURE"
LLM_TIMEOUT_SECONDS_ENV = "LLM_TIMEOUT_SECONDS"
LLM_MAX_RETRIES_ENV = "LLM_MAX_RETRIES"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
DEFAULT_LLM_PROVIDER_ENV = "DEFAULT_LLM_PROVIDER"
DEFAULT_LLM_PROVIDER = "mock"
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0
DEFAULT_LLM_MAX_RETRIES = 2

RANDOM_STATE = 42
LABEL_ORDER = ["negative", "neutral", "positive"]
SENTIMENT_MAPPING = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}

TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "max_features": 20000,
    "sublinear_tf": True,
    "stop_words": "english",
}

REQUIRED_DIRECTORIES = [
    APP_DIR,
    SRC_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    SCREENSHOTS_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    VECTORSTORE_DIR,
    NOTEBOOKS_DIR,
]

CORE_DEPENDENCIES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
]

PHASE3_DEPENDENCIES = {
    "torch": "2.4.1",
    "sentence-transformers": "3.0.1",
    "transformers": "4.44.2",
    "tqdm": "4.66.5",
}
