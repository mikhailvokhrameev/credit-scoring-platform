FROM ghcr.io/astral-sh/uv:0.13.6 AS uv
FROM python:3.10-slim
COPY --from=uv /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /workspace
COPY mlops/ mlops/
COPY services/serving/ services/serving/
WORKDIR /workspace/services/serving
RUN uv sync --locked --no-dev
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
