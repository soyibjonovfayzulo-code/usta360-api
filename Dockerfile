# USTA360 backend for a free Hugging Face Docker Space (CPU). COLMAP runs on CPU for Smart Scan.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends colmap libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000; storage must be writable by it.
RUN useradd -m -u 1000 user
WORKDIR /app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user app ./app
RUN mkdir -p /app/storage && chown user /app/storage

USER user
ENV USTA_ENV=production QT_QPA_PLATFORM=offscreen
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
