# Image used by every Kubeflow pipeline step (and handy for local container runs).
# Local build:      docker build -t health-habits:0.1.0 .
# x86 cluster build: docker buildx build --platform linux/amd64 -t <registry>/health-habits:0.1.0 --push .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Unprivileged user; pipeline steps only write to KFP artifact paths, never to /app.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

# Editable install keeps /app/src on the import path, so config paths resolve to /app.
RUN pip install -e . \
 && rm -rf /root/.cache

USER appuser

ENTRYPOINT ["health-habits"]
CMD ["--help"]
