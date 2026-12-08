FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config.py .env ./
COPY ml ml
CMD ["python", "ml/app.py"]
