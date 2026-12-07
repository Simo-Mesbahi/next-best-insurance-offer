FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir . \
    && groupadd --system --gid 10001 nbio \
    && useradd --system --uid 10001 --gid 10001 --no-create-home nbio \
    && mkdir /app/artifacts \
    && chown nbio:nbio /app/artifacts

USER 10001:10001
RUN python -m nbio train --output /app/artifacts/release.json

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD ["python", "-m", "nbio", "serve", "--artifact", "/app/artifacts/release.json", "--host", "0.0.0.0"]
