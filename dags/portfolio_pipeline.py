# dags/portfolio_pipeline.py
from datetime import datetime, timedelta
import os
from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_DIR = os.environ.get("PROJECT_DIR", "/opt/mlops-finance")
PYTHON = os.environ.get("PYTHON_BIN", "python")
FEATURES_GLOB = f"{PROJECT_DIR}/data/features/features_*.parquet"
RAW_DIR = f"{PROJECT_DIR}/data/raw"
FEAT_DIR = f"{PROJECT_DIR}/data/features"
ARTIFACTS = f"{PROJECT_DIR}/artifacts"
CONFIG = f"{PROJECT_DIR}/config/tickers.yaml"
TARGET = os.environ.get("TARGET_TICKER", "SPY")

default_args = {
    "owner": "portfolio-mlops",
    "depends_on_past": False,
    "email": ["porcherleo2@gmail.com"],     # <— destinataire(s)
    "email_on_failure": True,             # <— envoie email si échec
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="portfolio_pipeline",
    description="Ingestion → Features → Train → Backtest → Drift → Report → Prune",
    start_date=datetime(2025, 1, 1),
    schedule_interval="0 22 * * 1-5",   # jours ouvrés 22:00
    catchup=False,
    default_args=default_args,
    max_active_runs=1,
) as dag:

    ingest = BashOperator(
        task_id="ingest",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        LATEST=$(ls -1 {RAW_DIR}/prices_*.parquet 2>/dev/null | tail -n 1 || true)
        TODAY=$(date -u +%Y%m%d)
        if [ -n "$LATEST" ] && echo "$LATEST" | grep -q "$TODAY"; then
          echo "[ingest] Déjà un fichier pour aujourd'hui: $LATEST"
        else
          {PYTHON} src/ingest_prices.py --config {CONFIG} --period 2y --interval 1d --outdir {RAW_DIR}
        fi
        """,
    )

    features = BashOperator(
        task_id="features",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        {PYTHON} src/make_features.py --rawdir {RAW_DIR} --outdir {FEAT_DIR} --roll 20
        """,
    )

    train_ridge = BashOperator(
        task_id="train_ridge",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/train_ridge.py --features "$FEATURES" --target_ticker {TARGET} --outdir {ARTIFACTS} --mlflow
        """,
    )

    train_logreg = BashOperator(
        task_id="train_logreg",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/train_logistic.py --features "$FEATURES" --target_ticker {TARGET} --outdir {ARTIFACTS} --mlflow
        """,
    )

    backtest_ridge = BashOperator(
        task_id="backtest_ridge",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/backtest.py --features "$FEATURES" \
          --pred_csv {ARTIFACTS}/pred_test_ridge_{TARGET}.csv \
          --target_ticker {TARGET} --outdir {ARTIFACTS} --fee_bps 1 --opt_threshold --plot
        """,
    )

    backtest_logreg = BashOperator(
        task_id="backtest_logreg",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/backtest.py --features "$FEATURES" \
          --pred_csv {ARTIFACTS}/pred_test_logreg_{TARGET}.csv \
          --target_ticker {TARGET} --outdir {ARTIFACTS} --fee_bps 1 --opt_threshold --plot
        """,
    )

    train_arima = BashOperator(
        task_id="train_arima",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/train_arima.py --features "$FEATURES" --target_ticker {TARGET} --outdir {ARTIFACTS} --mlflow
        """,
    )

    backtest_arima = BashOperator(
        task_id="backtest_arima",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        FEATURES=$(ls -1 {FEATURES_GLOB} | tail -n 1)
        {PYTHON} src/backtest.py --features "$FEATURES" \
        --pred_csv {ARTIFACTS}/pred_test_arima_{TARGET}.csv \
        --target_ticker {TARGET} --outdir {ARTIFACTS} --fee_bps 1 --opt_threshold --plot
        """,
    )

    # --- NEW: monitoring dérive (PSI/KS)
    monitor_drift = BashOperator(
        task_id="monitor_drift",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        {PYTHON} src/monitor_drift.py \
          --features_glob "{PROJECT_DIR}/data/features/features_*.parquet" \
          --target_ticker {TARGET} \
          --out {ARTIFACTS}/drift_report.json
        """,
    )

    report = BashOperator(
        task_id="report",
        bash_command=f"""
        set -e
        cd {PROJECT_DIR}
        {PYTHON} src/report_html.py --artifacts {ARTIFACTS} --out {ARTIFACTS}/last_report.html
        """,
    )

    # --- NEW: prune (rotation fichiers: conserve 5 derniers)
    prune_files = BashOperator(
        task_id="prune_files",
        bash_command=f"""
        set -e
        for G in {RAW_DIR}/prices_*.parquet {FEAT_DIR}/features_*.parquet {ARTIFACTS}/backtest_*.csv {ARTIFACTS}/backtest_*.png; do
          CNT=$(ls -1 $G 2>/dev/null | wc -l || true)
          if [ "$CNT" -gt 5 ]; then
            ls -1 $G 2>/dev/null | head -n -5 | xargs -r rm -f
          fi
        done
        """,
    )

    fix_perms = BashOperator(
        task_id="fix_perms",
        bash_command=f"""
        set -e
        # rendez tout lisible/écrivable par l'user du conteneur (uid 50000:0)
        chown -R 50000:0 {PROJECT_DIR}/data {PROJECT_DIR}/artifacts || true
        chmod -R g+rwX,u+rwX {PROJECT_DIR}/data {PROJECT_DIR}/artifacts || true
        """,
    )

    ingest >> features >> [train_ridge, train_logreg, train_arima]
    train_arima >> backtest_arima
    [backtest_ridge, backtest_logreg, backtest_arima] >> monitor_drift >> report >> prune_files >> fix_perms

