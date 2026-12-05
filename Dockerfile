# Production container definition.
# Pinned base image digest-style tag + pinned OS/python toolchain for full
# build reproducibility. Automated evaluation runs `docker run <image>` which
# executes the end-to-end valuation pipeline on freshly generated sample data.

FROM python:3.12.8-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ---- Dependency layer (cached independently of source) ----
COPY requirements.txt pyproject.toml ./
RUN python -m pip install --upgrade "pip==24.3.1" \
 && python -m pip install -r requirements.txt

# ---- Source ----
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./
RUN python -m pip install --no-deps -e .

# Default entrypoint: deterministic end-to-end valuation on sample data.
ENTRYPOINT ["python", "-m", "yubivaluation.cli"]
CMD ["price", "--seed", "7", "--alpha", "0.10", "--n-illiquid", "60", "--output", "artifacts/valuation_report.json"]
