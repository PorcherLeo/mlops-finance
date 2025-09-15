# 📘 MLOps Finance – Predictive Portfolio Backtesting Pipeline

## 🚀 Overview
This project implements an **end-to-end MLOps pipeline** for financial time series forecasting and portfolio backtesting.  
It combines **data engineering, machine learning, backtesting, orchestration, and deployment** to simulate a production-ready workflow.

The goal is to **predict asset returns** (e.g., SPY) and evaluate trading strategies compared to a benchmark (Buy & Hold).

---

## 🛠️ Features

- **Data Ingestion**
  - Fetches market prices via `yfinance`
  - Saves raw data in **Parquet** format with versioning

- **Feature Engineering**
  - Returns, rolling volatility, SMA (20, 50), RSI, MACD
  - Lagged returns
  - Stored in `data/features`

- **Model Training**
  - Linear Regression, Ridge Regression, Logistic Regression
  - XGBoost (tree-based model)
  - Walk-forward cross-validation

- **Backtesting**
  - Simple rule: *if predicted return > 0 → long, else cash*
  - Metrics: Sharpe ratio, Max Drawdown, cumulative performance
  - Walkforward evaluation with rolling train/test windows

- **MLOps Components**
  - **Airflow DAG**: ingestion → features → training → backtest
  - **MLflow tracking**: metrics, models, parameters
  - **Dockerized pipeline** for reproducibility

- **API Deployment**
  - `FastAPI` service for real-time predictions
  - Example endpoint:  
    `GET /predict?ticker=SPY&model=ridge`

- **Reporting**
  - HTML and text reports with metrics and plots
  - Airflow UI dashboards
  - Planned: email alerts via SMTP

---

## 📂 Project Structure

mlops-finance/  
│── config/                   # Config files (tickers, parameters)  
│── data/  
│   ├── raw/                  # Raw parquet files (prices)  
│   └── features/             # Engineered features  
│── artifacts/                # Models, metrics, reports, backtests  
│── src/                      # Source code  
│   ├── ingest_prices.py      # Data ingestion  
│   ├── make_features.py      # Feature engineering  
│   ├── train_model.py        # Baseline training  
│   ├── train_ridge.py        # Ridge regression  
│   ├── train_logistic.py     # Logistic regression  
│   ├── train_xgb.py          # XGBoost training  
│   ├── backtest.py           # Simple backtest  
│   ├── backtest_walkforward.py # Walkforward backtest  
│   ├── report_html.py        # HTML reporting  
│   ├── api.py                # FastAPI prediction service  
│   └── dags/portfolio_pipeline.py # Airflow DAG  
│── docker-compose.yml        # Airflow + Postgres services  
│── README.md                 # Documentation  

---

## ⚡ Quickstart

### 1. Setup environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ingest market data
```bash
python src/ingest_prices.py --config config/tickers.yaml --period 10y --interval 1d --outdir data/raw
```

### 3. Generate features
```bash
python src/make_features.py --rawdir data/raw --outdir data/features --roll 20
```

### 4. Train models
```bash
python src/train_ridge.py --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
python src/train_xgb.py   --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
```

### 5. Backtest
```bash
python src/backtest.py --features data/features/features_XXXX.parquet --pred_csv artifacts/pred_test_ridge_SPY.csv --target_ticker SPY --outdir artifacts
```

### 6. Run walkforward evaluation
```bash
python src/backtest_walkforward.py --features data/features/features_XXXX.parquet --target_ticker SPY --model ridge --n_splits 6 --train_years 3 --test_months 6 --outdir artifacts
```

### 7. Serve API
```bash
uvicorn src.api:app --reload --port 8000
```

Test:
```bash
curl "http://127.0.0.1:8000/predict?ticker=SPY&model=ridge"
```

### 8. Orchestrate with Airflow
```bash
docker compose up airflow-init
docker compose up -d
```

UI available at: http://localhost:8080  

Trigger pipeline:
```bash
docker compose exec airflow-webserver airflow dags trigger portfolio_pipeline
```

---

## 📊 Example Metrics

- **Ridge Regression**:
  - r2_train: 0.13  
  - r2_test: -0.22  
  - rmse_test: 0.0112  

- **XGBoost**:
  - r2_train: 0.79  
  - r2_test: -0.53  
  - rmse_test: 0.0126  

- **Walkforward backtest**:
  - Sharpe ratio strategy: ~ -0.4  
  - Sharpe ratio benchmark: ~ 1.4  
  - Strategy underperforms vs Buy & Hold  

---

## ✅ Next Steps

- [ ] Configure **SMTP alerts** (requires Gmail 2FA or external SMTP like SendGrid)  
- [ ] Add **drift monitoring** (KS-test on returns distribution)  
- [ ] Deploy **dashboard** (Streamlit or Grafana) for visualization  

---

## 👨‍💻 Author
Developed by **Léo Porcher** as a full-stack **MLOps Finance pipeline** project.  
