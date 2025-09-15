#!/usr/bin/env python3
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
import glob, os, pandas as pd
from joblib import load
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse

app = FastAPI(title="Portfolio Predict API")

PROJECT_DIR = os.environ.get("PROJECT_DIR", ".")
ARTIFACTS = f"{PROJECT_DIR}/artifacts"
FEAT_GLOB = f"{PROJECT_DIR}/data/features/features_*.parquet"

def latest_features_path():
    fs = sorted(glob.glob(FEAT_GLOB))
    if not fs: raise FileNotFoundError("No features found")
    return fs[-1]

def prepare_latest_row(features_path: str, target_ticker: str):
    feats = pd.read_parquet(features_path)
    feats = feats.sort_index()
    # cible J+1 (non utilisée pour prediction live)
    tgt = f"ret_{target_ticker}"
    # features conformes: on retire ret_* contemporains
    X = feats.drop(columns=[c for c in feats.columns if c.startswith("ret_")], errors="ignore")
    last_dt = X.index.max()
    x_row = X.loc[[last_dt]]
    return last_dt, x_row

@app.get("/predict")
def predict(ticker: str = Query(..., alias="ticker"),
            model: str = Query("ridge", pattern="^(ridge|logreg)$")):
    try:
        fpath = latest_features_path()
        last_dt, X_last = prepare_latest_row(fpath, ticker)
        if model == "ridge":
            mpath = os.path.join(ARTIFACTS, f"ridge_{ticker}.joblib")
        else:
            mpath = os.path.join(ARTIFACTS, f"logreg_{ticker}.joblib")
        if not os.path.exists(mpath):
            raise FileNotFoundError(f"Model not found: {mpath}")
        pipe = load(mpath)
        yhat = float(pipe.predict(X_last)[0])
        return {
            "ticker": ticker,
            "model": model,
            "asof": str(last_dt),
            "y_pred": yhat,  # pour logreg: score centré ~ (p-0.5)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html><head><title>Portfolio Predict API</title></head>
    <body style="font-family:Arial;padding:16px">
      <h1>Portfolio Predict API</h1>
      <p>Endpoints utiles :</p>
      <ul>
        <li><a href="/docs">/docs</a> (Swagger UI)</li>
        <li><a href="/redoc">/redoc</a> (ReDoc)</li>
        <li><a href="/predict?ticker=SPY&model=ridge">/predict?ticker=SPY&model=ridge</a></li>
        <li><a href="/latest-report">/latest-report</a> (rapport HTML si disponible)</li>
        <li><a href="/healthz">/healthz</a> (health check)</li>
      </ul>
    </body></html>
    """

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.get("/latest-report")
def latest_report():
    import os, glob
    ARTIFACTS = os.environ.get("PROJECT_DIR", ".") + "/artifacts"
    paths = sorted(glob.glob(os.path.join(ARTIFACTS, "last_report.html")))
    if not paths:
        return JSONResponse({"error": "last_report.html not found"}, status_code=404)
    return FileResponse(paths[-1], media_type="text/html")