#!/usr/bin/env python3
"""
S3b – Classification logistique (signe du rendement J+1).
Astuce: on sauvegarde y_pred = p_pos - 0.5 pour que le backtest (seuil 0) fonctionne directement.
Usage:
  python src/train_logistic.py --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
"""
import argparse, os, json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from joblib import dump

def load_features(path: str) -> pd.DataFrame:
    try:  return pd.read_parquet(path, engine="pyarrow")
    except Exception: return pd.read_parquet(path, engine="fastparquet")

def build_xy_binary(feats: pd.DataFrame, target_ticker: str):
    X = feats.copy()
    tgt = f"ret_{target_ticker}"
    if tgt not in X.columns:
        raise ValueError(f"{tgt} absent dans les features.")
    # étiquette binaire = 1 si ret_{t+1} > 0, sinon 0
    y_next = X[tgt].shift(-1)
    y_bin = (y_next > 0).astype(int)
    # Respect causalité: supprime ret_* contemporains
    X = X.drop(columns=[c for c in X.columns if c.startswith("ret_")], errors="ignore")
    data = pd.concat([X, y_next.rename("y_next"), y_bin.rename("y")], axis=1).dropna()
    return data.drop(columns=["y","y_next"]), data["y"].astype(int), data["y_next"].astype(float)

def temporal_split(X, y, y_next, test_ratio=0.2):
    n = len(X); n_tr = int((1 - test_ratio) * n)
    return X.iloc[:n_tr], X.iloc[n_tr:], y.iloc[:n_tr], y.iloc[n_tr:], y_next.iloc[:n_tr], y_next.iloc[n_tr:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--C", type=float, default=1.0, help="Inverse de la régularisation (LogReg)")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    feats = load_features(args.features)
    X, y_bin, y_next = build_xy_binary(feats, args.target_ticker)
    X_train, X_test, y_train, y_test, y_next_tr, y_next_te = temporal_split(X, y_bin, y_next)

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(C=args.C, max_iter=200, n_jobs=None, solver="lbfgs"))
    ])
    pipe.fit(X_train, y_train)

    # Probas
    p_tr = pipe.predict_proba(X_train)[:,1]
    p_te = pipe.predict_proba(X_test)[:,1]
    y_pred_cls = (p_te >= 0.5).astype(int)

    # métriques classification
    metrics = {
        "auc_train": float(roc_auc_score(y_train, p_tr)),
        "auc_test": float(roc_auc_score(y_test, p_te)),
        "acc_test": float(accuracy_score(y_test, y_pred_cls)),
        "f1_test": float(f1_score(y_test, y_pred_cls)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "C": float(args.C),
    }

    # Sauvegardes
    model_path = os.path.join(args.outdir, f"logreg_{args.target_ticker}.joblib")
    dump(pipe, model_path)

    # Important: pour le backtest existant (seuil 0.0), on enregistre y_pred = p_pos - 0.5
    pred_csv = os.path.join(args.outdir, f"pred_test_logreg_{args.target_ticker}.csv")
    pd.DataFrame({
        "date": X_test.index,
        "y_true": y_next_te.values,         # rendement réel J+1 (continu)
        "y_pred": (p_te - 0.5),             # score centré 0, compatible backtest seuil=0
        "p_pos": p_te                       # pour info
    }).to_csv(pred_csv, index=False)

    with open(os.path.join(args.outdir, f"metrics_logreg_{args.target_ticker}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("[LogReg] Metrics:", metrics)
    print("[LogReg] Modèle →", model_path)
    print("[LogReg] Pred CSV →", pred_csv)

    if args.mlflow:
        try:
            import mlflow
            mlflow.set_experiment("mlops-finance-logreg")
            with mlflow.start_run(run_name=f"logreg_{args.target_ticker}"):
                mlflow.log_params({"model":"LogisticRegression","C":args.C,"target_ticker":args.target_ticker,"n_features":X.shape[1]})
                for k,v in metrics.items():
                    if isinstance(v,(int,float)): mlflow.log_metric(k,float(v))
                mlflow.log_artifact(model_path)
                mlflow.log_artifact(pred_csv)
                print("[LogReg] MLflow: run enregistré")
        except Exception as e:
            print(f"[LogReg] MLflow logging: {e}")

if __name__ == "__main__":
    main()
