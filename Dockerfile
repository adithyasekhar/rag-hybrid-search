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
COPY rag ./rag
ENV RAG_RERANKER=/models/reranker RAG_INDEX_DIR=/index
EXPOSE 8000
USER nobody
CMD ["uvicorn", "--factory", "rag.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
