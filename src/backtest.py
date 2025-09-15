#!/usr/bin/env python3
"""
S3 – Backtest avec frais et optimisation de seuil (facultatif).
Usage exemples :
  python src/backtest.py --features data/features/features_XXXX.parquet \
                         --pred_csv artifacts/pred_test_SPY.csv \
                         --target_ticker SPY --outdir artifacts \
                         --fee_bps 1 --opt_threshold --plot
"""
import argparse, os, numpy as np, pandas as pd
import matplotlib.pyplot as plt

def sharpe_ratio(returns: pd.Series, rf: float = 0.0):
    mu = returns.mean() - rf/252.0
    sigma = returns.std()
    return np.sqrt(252) * (mu / sigma) if sigma and np.isfinite(sigma) else np.nan

def max_drawdown(cum: pd.Series):
    peak = cum.cummax()
    dd = (cum / peak) - 1.0
    return dd.min()

def apply_strategy(preds_df: pd.DataFrame, threshold: float, fee_bps: float = 0.0):
    """preds_df index=date, cols=[y_true, y_pred] -> DataFrame avec ret_strat/ret_bench/cums."""
    signal = (preds_df["y_pred"].values > threshold).astype(int)
    ret_true = preds_df["y_true"].values
    # frais par CHANGEMENT de position
    turns = np.abs(np.diff(np.r_[signal[0], signal]))
    fee = (fee_bps / 1e4) * turns
    ret_strat = signal * ret_true - fee
    ret_bench = ret_true
    out = pd.DataFrame({
        "signal": signal,
        "ret_true": ret_true,
        "ret_strat": ret_strat,
        "ret_bench": ret_bench,
    }, index=preds_df.index)
    out["cum_strat"] = (1 + out["ret_strat"]).cumprod()
    out["cum_bench"] = (1 + out["ret_bench"]).cumprod()
    return out

def metrics_from(df_bt: pd.DataFrame):
    return {
        "sharpe_strat": float(sharpe_ratio(df_bt["ret_strat"])),
        "sharpe_bench": float(sharpe_ratio(df_bt["ret_bench"])),
        "mdd_strat": float(max_drawdown(df_bt["cum_strat"])),
        "mdd_bench": float(max_drawdown(df_bt["cum_bench"])),
        "final_cum_strat": float(df_bt["cum_strat"].iloc[-1]),
        "final_cum_bench": float(df_bt["cum_bench"].iloc[-1]),
        "hit_rate": float((np.sign(df_bt["ret_true"]) == (df_bt["signal"]*2-1)).mean()),
        "trade_days": int(df_bt["signal"].sum()),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=str, required=True, help="gardé pour compatibilité (non utilisé pour y_true)")
    ap.add_argument("--pred_csv", type=str, required=True)
    ap.add_argument("--target_ticker", type=str, default="SPY")
    ap.add_argument("--outdir", type=str, default="artifacts")
    ap.add_argument("--fee_bps", type=float, default=0.0, help="Frais (basis points) par changement de position")
    ap.add_argument("--opt_threshold", action="store_true", help="Optimise le seuil sur split validation (50/50)")
    ap.add_argument("--plot", action="store_true", help="Sauvegarde un PNG des courbes cumulées")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    preds = pd.read_csv(args.pred_csv, parse_dates=["date"])
    if not {"date", "y_true", "y_pred"}.issubset(preds.columns):
        raise ValueError("Le CSV de prédiction doit contenir 'date', 'y_true', 'y_pred'.")
    preds = preds.sort_values("date").set_index("date")

    # Optimisation de seuil (facultative) sur 1ère moitié (validation), applique sur 2ème (test)
    threshold = 0.0
    split_label = ""
    if args.opt_threshold and len(preds) >= 200:
        n = len(preds); n_val = int(0.5 * n)
        preds_val, preds_test = preds.iloc[:n_val], preds.iloc[n_val:]
        candidate_thresholds = np.quantile(preds_val["y_pred"].values, np.linspace(0.1, 0.9, 17))
        best_thr, best_sharpe = 0.0, -np.inf
        for thr in candidate_thresholds:
            bt_val = apply_strategy(preds_val, thr, fee_bps=args.fee_bps)
            s = sharpe_ratio(bt_val["ret_strat"])
            if np.isfinite(s) and s > best_sharpe:
                best_sharpe, best_thr = s, float(thr)
        bt = apply_strategy(preds_test, best_thr, fee_bps=args.fee_bps)
        metrics = metrics_from(bt); metrics["threshold"] = best_thr
        split_label = "_thrOpt"
    else:
        bt = apply_strategy(preds, threshold, fee_bps=args.fee_bps)
        metrics = metrics_from(bt); metrics["threshold"] = threshold

    out_csv = os.path.join(args.outdir, f"backtest_{args.target_ticker}{split_label}.csv")
    bt.to_csv(out_csv)

    if args.plot:
        fig = plt.figure(figsize=(8, 4))
        bt[["cum_strat", "cum_bench"]].plot(ax=plt.gca())
        plt.title(f"{args.target_ticker} — Cumul strat vs bench (thr={metrics['threshold']:.4f}, fee={args.fee_bps}bps)")
        plt.tight_layout()
        out_png = os.path.join(args.outdir, f"backtest_{args.target_ticker}{split_label}.png")
        plt.savefig(out_png, dpi=150)
        print("[BT] Plot →", out_png)

    print("[BT] Résumé:", metrics)
    print("[BT] CSV →", out_csv)

if __name__ == "__main__":
    main()
