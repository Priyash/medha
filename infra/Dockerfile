# Medha validation image: CUDA + PyTorch, the repo installed with model extras.
# Build:  docker build -f infra/Dockerfile -t medha:latest .
# Run:    docker run --gpus all -e HF_TOKEN -v $PWD/results:/app/results medha:latest \
#           python scripts/validate_at_scale.py --model gemma4-12b --bench facts --seeds 0 1 2
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/cache/hf PIP_NO_CACHE_DIR=1
WORKDIR /app

# non-root user; the sandboxed executor additionally drops to rlimits per child process
RUN useradd --create-home --uid 1000 medha && mkdir -p /cache/hf /app/results && chown -R medha /cache /app

COPY --chown=medha pyproject.toml README.md LICENSE ./
COPY --chown=medha medha ./medha
COPY --chown=medha scripts ./scripts
COPY --chown=medha tests ./tests
COPY --chown=medha docs ./docs

RUN pip install -e ".[models,dev]" peft accelerate
USER medha

# sanity check at build time: the CPU test suite must pass inside the image
RUN python -m pytest -q -x tests
CMD ["python", "scripts/validate_at_scale.py", "--help"]
