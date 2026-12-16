FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY apt_hunter /app/apt_hunter
COPY memory /app/memory

RUN mkdir -p /app/data/ics

EXPOSE 8080

CMD ["python3", "-m", "apt_hunter", "serve"]
