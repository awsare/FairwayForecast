# Builds an image that serves forecasts. The model is trained while the image is built.
FROM python:3.15-slim

# uv, the same version used to write uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# paths.py finds the data relative to the source code, so both live under /app
WORKDIR /app

# Dependencies first: Docker reuses this layer until one of these two files changes
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then the code, configs and data
COPY src src
COPY scripts scripts
COPY configs configs
COPY data/raw data/raw
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH"

ENV OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 GIT_PYTHON_REFRESH=quiet

# Train, register and promote the model
RUN python scripts/prepare.py \
    && python scripts/backtest.py \
    && python scripts/register.py \
    && python scripts/promote.py

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn fairwayforecast.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
