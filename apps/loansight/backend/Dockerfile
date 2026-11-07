FROM ghcr.io/astral-sh/uv:0.13.6 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /uvx /bin/
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN apt-get update && apt-get install -y postgresql-client gcc libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY manage.py .
COPY loan_sight loan_sight/
COPY api api/
COPY ml_models ml_models/
EXPOSE 8000
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
