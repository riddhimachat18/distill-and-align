# Build from the repo root:  docker build -f serve/Dockerfile -t distill-align:latest .
FROM python:3.11-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src/ /app/src/
COPY serve/server.py /app/server.py
COPY export/model /app/model
ENV HF_HOME=/tmp/hf PORT=8080 MODEL_DIR=/app/model TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# OpenShift runs an arbitrary UID in group 0: give group 0 the same perms as the owner
RUN chgrp -R 0 /app && chmod -R g=u /app
USER 1001
EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
