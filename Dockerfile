FROM python:3.12-slim

WORKDIR /app

RUN mkdir -p /app/input /app/output /app/logs

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

VOLUME /app/input
VOLUME /app/output

CMD ["python", "app/app.py"]
