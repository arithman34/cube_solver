FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PORT=7860

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY cube cube
COPY backend backend
COPY frontend frontend
RUN uv sync --locked --no-dev

RUN python -c "from cube.kociemba.tables import get_tables; get_tables()"

EXPOSE 7860
CMD ["sh", "-c", "exec fastapi run backend/main.py --host 0.0.0.0 --port $PORT"]
