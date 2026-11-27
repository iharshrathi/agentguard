# ---- stage 1: build the React dashboard -------------------------------------------------
FROM node:22-alpine AS dashboard
WORKDIR /dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

# ---- stage 2: the API (serves the built dashboard too) -----------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres,redis,otlp]"

COPY benchmarks ./benchmarks
COPY --from=dashboard /dashboard/dist ./dashboard/dist

RUN useradd --create-home agentguard && mkdir -p /app/workspace && chown -R agentguard /app
USER agentguard

ENV AGENTGUARD_WORKSPACE_DIR=/app/workspace
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["agentguard", "serve", "--host", "0.0.0.0", "--port", "8000"]
