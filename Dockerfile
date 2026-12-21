# Dockerfile - serves the model that train.py just created
# (GitHub Actions runs train.py BEFORE docker build, so model.pkl already exists)

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY templates/ templates/
COPY model.pkl .

EXPOSE 5001

CMD ["python", "app.py"]
