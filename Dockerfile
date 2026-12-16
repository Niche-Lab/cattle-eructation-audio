# The API of the eructation detector (api.py), without weights and without data.
# The torch wheel pinned in pyproject.toml carries the CUDA libraries, so the image
# runs on a GPU with `docker run --gpus all` and on the CPU without that option.
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/Niche-Lab/cattle-eructation-audio" \
      org.opencontainers.image.description="API of the eructation detector for cattle halter recordings" \
      org.opencontainers.image.licenses="MIT"

# ERUCTATION_DATA: the API refuses a request path outside the mounted data folder
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    ERUCTATION_DATA=/data

WORKDIR /app

# the pinned dependencies of pyproject.toml, with the api extra
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\n'.join(p['dependencies'] + p['optional-dependencies']['api']))" > requirements.txt \
    && pip install -r requirements.txt

COPY config.yaml *.py ./

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
