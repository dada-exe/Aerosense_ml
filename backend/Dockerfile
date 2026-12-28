FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    django djangorestframework psycopg2-binary mlflow requests pillow pyyaml \
    "gunicorn==23.0.0" "whitenoise==6.8.2" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir "ultralytics==8.4.239"

COPY . /app

EXPOSE 8000
