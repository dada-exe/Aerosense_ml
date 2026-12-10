FROM python:3.11-slim

WORKDIR /app/ml

RUN pip install --no-cache-dir prefect mlflow numpy pandas scikit-learn requests

COPY . /app/ml