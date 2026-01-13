FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /build

# Installer dépendances système pour compilation
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential git wget gcc g++ python3-dev \
        gcc-12 g++-12 libstdc++-12-dev && \
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100 && \
    rm -rf /var/lib/apt/lists/*

ENV CC=gcc CXX=g++

# Copier requirements
COPY requirements.txt /build/requirements.txt

# Installer pip + wheel et créer wheels pour éviter compilation runtime
RUN python -m pip install --upgrade pip setuptools wheel && \
    pip wheel --no-cache-dir -r /build/requirements.txt -w /wheels || true

# Copier uniquement le code nécessaire pour construire l'application
# (les gros dossiers `data/`, `models/`, `mlruns/` sont exclus via .dockerignore)
COPY src/ /build/app/src/
COPY api/ /build/app/api/
COPY predict.py /build/app/predict.py
COPY requirements.txt /build/requirements.txt

# =========================
# Stage 2: Runtime
# =========================
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime AS runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Installer runtime minimal
RUN apt-get update && \
    apt-get install -y --no-install-recommends wget ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Installer DVC (avec support S3/MinIO)
RUN pip install --upgrade pip && pip install "dvc[s3]"

# Copier wheels et installer
COPY --from=builder /wheels /wheels
COPY --from=builder /build/requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel && \
    if [ -d /wheels ] && [ "$(ls -A /wheels)" ]; then \
        pip install --no-index --find-links=/wheels -r /app/requirements.txt --no-cache-dir; \
    else \
        pip install --no-cache-dir -r /app/requirements.txt; \
    fi

# Copier code source final
COPY --from=builder /build/app /app

ENV PYTHONPATH=/app

# Exposer ports FastAPI
EXPOSE 8000

# Pull data & modèles depuis DVC au lancement et démarrer FastAPI
CMD bash -c "dvc pull && uvicorn api.main:app --host 0.0.0.0 --port 8000"
