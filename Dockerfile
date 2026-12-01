FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface/sentence_transformers

WORKDIR /app

# Install pinned Python dependencies first for better Docker layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application source (raw data, vectorstore, .env, and caches are mounted via volumes at runtime)
COPY api/ /app/api/
COPY app/ /app/app/
COPY src/ /app/src/
COPY tools/ /app/tools/
COPY data/processed/preprocessing_summary.json /app/data/processed/preprocessing_summary.json
COPY data/processed/retrieval_eval_queries.json /app/data/processed/retrieval_eval_queries.json
COPY data/processed/retrieval_ablation_queries_v2.json /app/data/processed/retrieval_ablation_queries_v2.json
COPY data/processed/agent_e2e_eval_queries_v2.json /app/data/processed/agent_e2e_eval_queries_v2.json
COPY reports/ /app/reports/
COPY .env.example /app/.env.example

EXPOSE 8000 8601 8602

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
