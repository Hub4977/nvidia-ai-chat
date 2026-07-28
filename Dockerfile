FROM python:3.11-slim

WORKDIR /app

# Install system deps (ffmpeg for voice, git for potential use)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg git && \
    rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ai_chat_cloud.py .
COPY ai_web_static/ ai_web_static/

# Create directories for runtime data
RUN mkdir -p /app/chat_history /app/upload_tmp

# Environment defaults
ENV RENDER=true
ENV PORT=5000
ENV NVIDIA_API_KEY=""

EXPOSE 5000

# Gunicorn for production (2 workers, gevent for SSE streaming)
CMD ["gunicorn", "ai_chat_cloud:app", "--bind", "0.0.0.0:5000", "--workers", "2", "--worker-class", "gevent", "--timeout", "120", "--access-logfile", "-"]
