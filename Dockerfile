# syntax=docker/dockerfile:1

# Stage 1: install the serving dependencies into a virtual environment.
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY app/requirements.txt requirements.txt
RUN pip install -r requirements.txt

# Stage 2: the runtime image. Only the virtual environment and the serving code are copied in.
# No model, no data and no credentials: the model is fetched from the registry at start-up.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000

# Identifies the build. The workflows pass the Git tree hash, so the same code always
# gives the same revision whichever branch built it.
ARG APP_REVISION=dev
ENV APP_REVISION=${APP_REVISION}
LABEL org.opencontainers.image.source="https://github.com/EmilioYared/velib-forecaster"       org.opencontainers.image.revision="${APP_REVISION}"

RUN useradd --create-home --uid 10001 appuser
WORKDIR /srv

COPY --from=builder /opt/venv /opt/venv
COPY app/ app/
COPY ml/__init__.py ml/model.py ml/drift.py ml/

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=3)"

# The platform supplies PORT. exec makes uvicorn PID 1 so it receives SIGTERM directly.
CMD ["sh", "-c", "exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port \"$PORT\" --no-access-log"]
