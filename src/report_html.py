#!/usr/bin/env python3
import argparse, os, glob, json
from datetime import datetime

HTML_TMPL = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Portfolio Report</title>
<style>
body{{font-family:Arial;padding:20px}}
pre{{background:#f6f6f6;padding:10px}}
</style>
</head><body>
<h1>Portfolio Report</h1>
<p>Généré: {now}</p>
<h2>Métriques</h2>
<pre>{metrics}</pre>
<h2>Artefacts</h2>
<ul>
{links}
</ul>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    arts = sorted(glob.glob(os.path.join(args.artifacts, "*")))
    metrics_files = [p for p in arts if os.path.basename(p).startswith(("metrics_", "metrics_xgb_", "metrics_ridge_", "metrics_logreg_")) and p.endswith(".json")]
    links = []
    metrics_obj = {}
    for p in arts:
        name = os.path.basename(p)
        if any(name.endswith(ext) for ext in (".png",".csv",".json",".joblib",".json",".html")):
            links.append(f'<li><a href="{name}">{name}</a></li>')
    for mf in metrics_files:
        try:
            with open(mf,"r") as f:
                metrics_obj[os.path.basename(mf)] = json.load(f)
        except Exception:
            pass

    html = HTML_TMPL.format(
        now=datetime.utcnow().isoformat()+"Z",
        metrics=json.dumps(metrics_obj, indent=2),
        links="\n".join(links)
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out,"w") as f:
        f.write(html)
    print("[REPORT] écrit →", args.out)

if __name__ == "__main__":
    main()
