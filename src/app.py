# app/app.py
import glob, os, json, pandas as pd
import streamlit as st

ART = os.environ.get("ARTIFACTS_DIR", "artifacts")

st.set_page_config(page_title="Portfolio Dashboard", layout="wide")
st.title("📊 Portfolio MLops — Dashboard")

# Métriques
st.subheader("Métriques modèles")
metrics_files = sorted(glob.glob(os.path.join(ART, "metrics_*.json")))
cols = st.columns(2)
all_metrics = []
for mf in metrics_files:
    try:
        with open(mf) as f:
            m = json.load(f); m["file"] = os.path.basename(mf); all_metrics.append(m)
    except: pass
if all_metrics:
    st.dataframe(pd.DataFrame(all_metrics))
else:
    st.info("Aucune métrique trouvée.")

# Backtests
st.subheader("Backtests")
bt_files = sorted(glob.glob(os.path.join(ART, "backtest_*.csv")))
chosen = st.selectbox("Backtest", [os.path.basename(x) for x in bt_files])
if chosen:
    df = pd.read_csv(os.path.join(ART, chosen), parse_dates=["date"]).set_index("date")
    st.line_chart(df[["cum_strat","cum_bench"]])
    st.dataframe(df.tail(10))
else:
    st.info("Aucun backtest CSV trouvé.")

# Dernier rapport
rep = os.path.join(ART, "last_report.html")
if os.path.exists(rep):
    st.markdown(f"[Ouvrir le dernier rapport HTML]({rep})")
