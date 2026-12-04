# Builds the Space from the GitHub repo, so the code lives in one place.
# Use "Factory rebuild" in the Space settings to pick up new commits.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv

ARG BRANCH=main
RUN git clone --depth 1 --branch $BRANCH https://github.com/arithman34/cube_solver.git /app

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    PORT=7860

RUN uv sync --locked --no-dev
RUN python -c "from cube.kociemba.tables import get_tables; get_tables()"

EXPOSE 7860
CMD ["sh", "-c", "exec fastapi run backend/main.py --host 0.0.0.0 --port $PORT"]
