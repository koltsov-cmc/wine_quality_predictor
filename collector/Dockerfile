FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config.py .env ./
COPY collector collector
COPY data data
CMD ["python", "collector/app.py"]
