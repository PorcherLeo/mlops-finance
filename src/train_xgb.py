#!/usr/bin/env python3
import argparse, os, json, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import xgboost as xgb  # fallback bas niveau (DMatrix)

def load_features(path):
    try: return pd.read_parquet(path, engine="pyarrow")
    except Exception: return pd.read_parquet(path, engine="fastparquet")

def build_xy(feats: pd.DataFrame, target_ticker: str):
    X = feats.copy()
    tgt = f"ret_{target_ticker}"
    if tgt not in X.columns: raise ValueError(f"{tgt} absent")
    y = X[tgt].shift(-1)
    # évite fuite triviale
    X = X.drop(columns=[c for c in [f"price_{target_ticker}"] if c in X.columns], errors="ignore")
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    return data.drop(columns=["y"]), data["y"].astype(float)

def metrics_dict(y_tr, p_tr, y_te, p_te, best_iter=None, used_fallback=0):
    return {
        "r2_train": float(r2_score(y_tr, p_tr)),
        "r2_test": float(r2_score(y_te, p_te)),
        "rmse_test": float(mean_squared_error(y_te, p_te) ** 0.5),
        "mae_test": float(mean_absolute_error(y_te, p_te)),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "best_iteration": int(best_iter) if best_iter is not None else -1,
        "used_fallback_train_api": int(used_fallback),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    feats = load_features(args.features)
    X, y = build_xy(feats, args.target_ticker)

    n = len(X); n_train = int(0.8*n)
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]

    # hyperparams communs
    lr = 0.03; md = 4; subs = 0.8; cols = 0.8; reg_l = 1.0
    tree_m = "hist"  # ignoré si non supporté

    model_path = os.path.join(args.outdir, f"xgb_{args.target_ticker}.json")
    pred_csv   = os.path.join(args.outdir, f"pred_test_xgb_{args.target_ticker}.csv")
    used_fallback = 0
    best_iter = None

    # ---------- Tentative 1 : API sklearn .fit avec early stopping ----------
    try:
        model = XGBRegressor(
            n_estimators=500, learning_rate=lr, max_depth=md,
            subsample=subs, colsample_bytree=cols, reg_lambda=reg_l,
            random_state=42, n_jobs=-1, tree_method=tree_m,
        )
        vsz = max(50, int(0.1 * len(X_train)))
        X_tr, X_val = X_train.iloc[:-vsz], X_train.iloc[-vsz:]
        y_tr, y_val = y_train.iloc[:-vsz], y_train.iloc[-vsz:]
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            early_stopping_rounds=50,
            verbose=False,
        )
        best_iter = getattr(model, "best_iteration", None)
        pred_tr = model.predict(X_train)
        pred_te = model.predict(X_test)
        model.save_model(model_path)

    # ---------- Tentative 2 : API sklearn .fit sans early stopping ----------
    except TypeError:
        try:
            model = XGBRegressor(
                n_estimators=500, learning_rate=lr, max_depth=md,
                subsample=subs, colsample_bytree=cols, reg_lambda=reg_l,
                random_state=42, n_jobs=-1, tree_method=tree_m,
            )
            model.fit(X_train, y_train, verbose=False)
            pred_tr = model.predict(X_train)
            pred_te = model.predict(X_test)
            model.save_model(model_path)
        # ---------- Tentative 3 : API bas niveau xgb.train (DMatrix) ----------
        except TypeError:
            used_fallback = 1
            dtr = xgb.DMatrix(X_train, label=y_train)
            dte = xgb.DMatrix(X_test,  label=y_test)
            # petit split interne train/val
            vsz = max(50, int(0.1 * len(X_train)))
            d_tr = xgb.DMatrix(X_train.iloc[:-vsz], label=y_train.iloc[:-vsz])
            d_val = xgb.DMatrix(X_train.iloc[-vsz:],  label=y_train.iloc[-vsz:])

            params = {
                "objective": "reg:squarederror",
                "eta": lr,
                "max_depth": md,
                "subsample": subs,
                "colsample_bytree": cols,
                "lambda": reg_l,
                "seed": 42,
            }
            num_boost_round = 2000
            booster = xgb.train(
                params,
                d_tr,
                num_boost_round=num_boost_round,
                evals=[(d_val, "eval")],
                early_stopping_rounds=50,
                verbose_eval=False,
            )
            best_iter = booster.best_iteration if hasattr(booster, "best_iteration") else None
            pred_tr = booster.predict(dtr, iteration_range=(0, booster.best_iteration+1 if best_iter else 0))
            pred_te = booster.predict(dte, iteration_range=(0, booster.best_iteration+1 if best_iter else 0))
            booster.save_model(model_path)

    # métriques
    metrics = metrics_dict(y_train, pred_tr, y_test, pred_te, best_iter, used_fallback)

    # sorties
    pd.DataFrame({"date": X_test.index, "y_true": y_test.values, "y_pred": pred_te}).to_csv(pred_csv, index=False)
    with open(os.path.join(args.outdir, f"metrics_xgb_{args.target_ticker}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("[S3c] Metrics XGB:", metrics)
    print("[S3c] Modèle →", model_path)
    print("[S3c] Pred CSV →", pred_csv)

    if args.mlflow:
        try:
            import mlflow
            mlflow.set_experiment("mlops-finance-xgb")
            with mlflow.start_run(run_name=f"xgb_{args.target_ticker}"):
                mlflow.log_params({"model":"XGBRegressor/DMatrix-fallback","target_ticker":args.target_ticker,"n_features":X.shape[1]})
                for k,v in metrics.items():
                    if isinstance(v,(int,float)): mlflow.log_metric(k,float(v))
                mlflow.log_artifact(model_path)
                mlflow.log_artifact(pred_csv)
                print("[S3c] MLflow: run enregistré")
        except Exception as e:
            print(f"[S3c] MLflow logging: {e}")

if __name__ == "__main__":
    main()
