FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /app/state

ENV PYTHONUNBUFFERED=1
ENV CTA_DRY_RUN=true
CMD ["python", "-u", "runner.py"]
