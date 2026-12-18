FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.7.11 /uv /uvx /bin/

ARG APP_HOME="/opt/cvae2-landice"

USER 9876:9876

WORKDIR ${APP_HOME}
COPY --chown=9876:9876 . .

# torch comes from the CPU-only wheel index (pyproject [tool.uv.sources]), so the image carries no CUDA.
RUN uv sync --frozen --no-cache --no-dev --compile-bytecode

ENV PATH="${APP_HOME}/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["cvae2-landice"]
