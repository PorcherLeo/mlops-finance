# Dockerfile
FROM python:3.12-slim

WORKDIR /app

# Déps système minimales
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Copie du projet
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Déps additionnelles pour S3+API+plots
RUN pip install --no-cache-dir \
    scikit-learn==1.4.2 joblib==1.3.2 xgboost==1.7.6 \
    fastapi==0.115.0 uvicorn[standard]==0.30.6 \
    matplotlib==3.8.4 scipy==1.13.1 mlflow==2.14.0

COPY . /app

ENV PROJECT_DIR=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
