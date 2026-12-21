FROM python:3.12-slim
WORKDIR /app
# CPU-only torch keeps the image small; the reranker is a 22M-parameter model.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the reranker into the image so startup needs no download: the model's own published files at a pinned
# revision (not re-saved through transformers), readable by any user, since neither `nobody` nor Lambda's runtime
# user is root.
RUN python -c "from huggingface_hub import snapshot_download as get; \
get('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', \
local_dir='/models/reranker', allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', \
'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt'])" \
 && rm -rf /models/reranker/.cache && chmod -R a+rX /models
# AWS Lambda Web Adapter: the same image runs as a plain container (docker compose) and as a Lambda function
# behind API Gateway. Outside Lambda the extension is inert.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
COPY rag ./rag
ENV RAG_RERANKER=/models/reranker RAG_INDEX_DIR=/index HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/healthz AWS_LWA_ASYNC_INIT=true PYTHONUNBUFFERED=1
EXPOSE 8000
USER nobody
# Fail the build, not the first request, if the runtime user can't load the baked model.
RUN python -c "from rag.rerank import CrossEncoderReranker as R; R('/models/reranker')"
CMD ["uvicorn", "--factory", "rag.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
