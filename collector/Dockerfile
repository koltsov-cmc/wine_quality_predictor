FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 10 --upgrade "pip>=25.2" \
    && pip install --no-cache-dir --timeout 120 --retries 10 --resume-retries 10 -r requirements.txt
COPY config.py .env ./
COPY collector collector
COPY data data
CMD ["python", "collector/app.py"]
