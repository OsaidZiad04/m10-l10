# Lab 10 — backend Dockerfile.
# Build context must be the repository root:
# docker build -t m10-api -f api/Dockerfile .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first so Docker can cache this layer.
COPY api/requirements.txt /app/api/requirements.txt

RUN python -m pip install --upgrade pip \
    && pip install -r /app/api/requirements.txt

# Install the spaCy English model required by /extract.
# Direct wheel install avoids downloader URL issues.
RUN pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# Copy the backend package after dependencies.
COPY api /app/api

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]