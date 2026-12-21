FROM python:3.12-slim

WORKDIR /app

COPY app.py /app/

RUN pip install --no-cache-dir flask==3.1.3

EXPOSE 8100

CMD ["python", "app.py"]
