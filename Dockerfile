FROM python:3.12-slim
WORKDIR /app
# CPU-only torch keeps the image small; the reranker is a 22M-parameter model.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the reranker into the image so startup needs no download.
RUN python -c "from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T; \
n='cross-encoder/ms-marco-MiniLM-L6-v2'; T.from_pretrained(n).save_pretrained('/models/reranker'); \
M.from_pretrained(n).save_pretrained('/models/reranker')"
# AWS Lambda Web Adapter: the same image runs as a plain container (docker compose) and as a Lambda function
# behind API Gateway. Outside Lambda the extension is inert.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
COPY rag ./rag
ENV RAG_RERANKER=/models/reranker RAG_INDEX_DIR=/index HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/healthz AWS_LWA_ASYNC_INIT=true PYTHONUNBUFFERED=1
EXPOSE 8000
USER nobody
CMD ["uvicorn", "--factory", "rag.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
