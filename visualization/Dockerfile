FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY config.py .env ./
COPY visualization visualization
CMD ["python", "visualization/app.py"]
