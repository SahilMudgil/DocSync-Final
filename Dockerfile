# DocSync image: CLI + Streamlit dashboard.
# Build:  docker build -t docsync .                 (with dense retrieval, ~1 GB)
#         docker build -t docsync --build-arg WITH_ML=false .   (slim, fast mode + TF-IDF only)
# Run:    docker run -p 8501:8501 --env-file .env docsync
#         docker run --rm -v "$PWD:/repo" docsync docsync check --repo /repo --base HEAD~1

FROM python:3.12-slim AS builder
ARG WITH_ML=true
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt requirements-ml.txt ./
RUN pip install -r requirements.txt \
 && if [ "$WITH_ML" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-ml.txt; \
    fi
COPY pyproject.toml README.md ./
COPY docsync ./docsync
RUN pip install --no-deps .
# Bake the embedding model into the image so the first request does not download it
ENV HF_HOME=/opt/hf
RUN if [ "$WITH_ML" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi; mkdir -p /opt/hf

FROM python:3.12-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 docsync
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=docsync:docsync /opt/hf /opt/hf
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY --chown=docsync:docsync . .
RUN git config --system --add safe.directory '*' \
 && git config --system user.name "DocSync" && git config --system user.email "docsync@localhost"
USER docsync
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"
CMD ["streamlit", "run", "dashboard/streamlit_app.py"]
