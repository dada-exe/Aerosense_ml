FROM python:3.11-slim

WORKDIR /app/ml

RUN pip install --no-cache-dir \
    "prefect==3.9.9" "mlflow==2.17.0" \
    numpy pandas scikit-learn requests

COPY . /app/ml