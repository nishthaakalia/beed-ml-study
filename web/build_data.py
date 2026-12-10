"""Builds web/data.js from the real result files of the study (no numbers are typed by hand)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Version 1" / "code_v1" / "results"
DATA = ROOT / "Version 1" / "code_v1" / "data" / "BEED_Data.csv"

out = {}
cv = pd.read_csv(RES / "cv_summary.csv")
out["cv"] = cv.round(4).to_dict("records")
h = pd.read_csv(RES / "holdout_metrics.csv")
cols = ["task", "protocol", "features", "model", "accuracy", "macro_f1", "f1_ci_lo", "f1_ci_hi", "auc", "ece"]
out["holdout"] = h[cols].round(4).where(h[cols].notna(), None).to_dict("records")
b = pd.read_csv(RES / "leakage_block_size_curve.csv")
bc = b.groupby(["model", "gap", "block_size"]).macro_f1.mean().round(4).reset_index()
out["block_curve"] = bc.to_dict("records")
out["edge"] = pd.read_csv(RES / "edge_deployment.csv").round(4).to_dict("records")
d = pd.read_csv(DATA)
ex = {}
for c in range(4):
    rows = d[d.y == c].iloc[::80].head(25)  # 25 evenly spaced real rows per class
    ex[str(c)] = [{"row": int(i), "x": [int(v) for v in r[[f"X{k}" for k in range(1, 17)]]]} for i, r in rows.iterrows()]
out["examples"] = ex
out["structure"] = json.loads((RES / "provenance_summary.json").read_text())
(ROOT / "web" / "data.js").write_text("const DATA = " + json.dumps(out) + ";\n")
print("web/data.js written:", (ROOT / "web" / "data.js").stat().st_size, "bytes")
