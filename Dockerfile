FROM python:3.12-slim

WORKDIR /app

# 1. Install dependencies first (Docker caches this layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Copy the app, the model and the HTML template
COPY app.py model.pkl ./
COPY templates/ ./templates/

EXPOSE 8100

CMD ["python", "app.py"]
