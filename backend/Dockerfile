FROM python:3.11-slim-bookworm AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && groupadd --system docintel \
    && useradd --system --gid docintel --create-home docintel \
    && install -d -o docintel -g docintel /data/storage \
        /home/docintel/.paddlex /home/docintel/.cache/huggingface
COPY app ./app
COPY alembic.ini .
COPY migrations ./migrations

USER docintel
CMD ["alembic", "upgrade", "head"]

FROM app AS worker

USER root
COPY requirements-worker.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install -r requirements-worker.txt
USER docintel
