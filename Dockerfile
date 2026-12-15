FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/sententia
RUN chown app:app .
USER app

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY --chown=app . .
RUN mkdir -p logs

ENV PATH="/home/app/sententia/.venv/bin:$PATH" PORT=7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["python", "app.py"]
