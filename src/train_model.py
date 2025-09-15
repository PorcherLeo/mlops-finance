#!/usr/bin/env python3
"""
S3 – Entraînement modèle baseline (LinearRegression) pour prédire le rendement J+1 d'un ticker.
Usage:
  python src/train_model.py --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
"""
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from joblib import dump

def load_features(path: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception:
        return pd.read_parquet(path, engine="fastparquet")

def build_xy(feats: pd.DataFrame, target_ticker: str) -> tuple[pd.DataFrame, pd.Series]:
    # Colonnes candidates = toutes les features S2
    X = feats.copy()
    # Cible = ret du ticker au jour suivant
    tgt_col = f"ret_{target_ticker}"
    if tgt_col not in X.columns:
        raise ValueError(f"Colonne cible absente: {tgt_col}")
    y = X[tgt_col].shift(-1)  # J+1
    # Retirer colonnes “fuites” évidentes: la série de prix brute du ticker cible (optionnel)
    leak_cols = [c for c in X.columns if c == f"price_{target_ticker}"]
    X = X.drop(columns=leak_cols, errors="ignore")
    # Drop lignes avec NaN sur y ou X
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    y = data["y"].astype(float)
    X = data.drop(columns=["y"])
    return X, y

def temporal_split(X: pd.DataFrame, y: pd.Series, test_size=0.2):
    n = len(X)
    n_train = int((1 - test_size) * n)
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]
    return X_train, X_test, y_train, y_test

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=str, required=True, help="Fichier parquet des features S2")
    ap.add_argument("--target_ticker", type=str, default="SPY", help="Ticker cible (ex: SPY, QQQ, AAPL)")
    ap.add_argument("--outdir", type=str, default="artifacts", help="Dossier de sortie")
    ap.add_argument("--mlflow", action="store_true", help="Log vers MLflow si installé")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    feats = load_features(args.features)

    X, y = build_xy(feats, args.target_ticker)
    X_train, X_test, y_train, y_test = temporal_split(X, y, test_size=0.2)

    model = LinearRegression()
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    # --- métriques numériques uniquement ---
    metrics = {
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_test": float(r2_score(y_test, pred_test)),
        "rmse_test": float(mean_squared_error(y_test, pred_test) ** 0.5),
        "mae_test": float(mean_absolute_error(y_test, pred_test)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    # si tu veux être ceinture+bretelles:
    metrics_num = {k: float(v) for k, v in metrics.items()}

    # Sauvegardes
    model_path = os.path.join(args.outdir, f"model_{args.target_ticker}.joblib")
    dump(model, model_path)
    with open(os.path.join(args.outdir, f"metrics_{args.target_ticker}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Export prédictions test (avec dates)
    idx_test = X_test.index if isinstance(X_test.index, pd.DatetimeIndex) else pd.Index(range(len(X_test)))
    pred_df = pd.DataFrame({"date": idx_test, "y_true": y_test.values, "y_pred": pred_test})
    pred_df.to_csv(os.path.join(args.outdir, f"pred_test_{args.target_ticker}.csv"), index=False)

    print("[S3] Entraînement terminé")
    print("[S3] Metrics:", metrics)
    print("[S3] Modèle →", model_path)

    if args.mlflow:
        try:
            import mlflow
            mlflow.set_experiment("mlops-finance-baseline")
            with mlflow.start_run(run_name=f"linreg_{args.target_ticker}"):
                mlflow.log_params({
                    "model": "LinearRegression",
                    "target_ticker": args.target_ticker,
                    "n_features": X.shape[1],
                })
                mlflow.log_metrics(metrics_num)
                mlflow.log_artifact(model_path)
                mlflow.log_artifact(os.path.join(args.outdir, f"metrics_{args.target_ticker}.json"))
                mlflow.log_artifact(os.path.join(args.outdir, f"pred_test_{args.target_ticker}.csv"))
                print("[S3] MLflow: run enregistré")
        except Exception as e:
            print(f"[S3] MLflow non disponible ou échec logging: {e}")

if __name__ == "__main__":
    main()
