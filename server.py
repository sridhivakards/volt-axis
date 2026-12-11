import csv
import io
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "battery_cleaned.csv")
EOL_AH = 1.4

F_SOH = [
    "cycle",
    "discharge_time_s",
    "mean_voltage",
    "min_voltage",
    "max_temp_c",
    "mean_temp_c",
]
F_RUL = F_SOH + ["capacity_ah_sm", "cap_slope"]


def train_models():
    df = pd.read_csv(CSV_PATH)
    soh_model = RandomForestRegressor(
        n_estimators=300, random_state=42, min_samples_leaf=2
    ).fit(df[F_SOH], df["soh_pct"])

    rul_train = df[df["rul"].notna()]
    rul_model = RandomForestRegressor(
        n_estimators=300, random_state=42, min_samples_leaf=3
    ).fit(rul_train[F_RUL], rul_train["rul"])

    medians = {col: float(df[col].median()) for col in F_SOH if col != "cycle"}
    return soh_model, rul_model, medians


SOH_MODEL, RUL_MODEL, FEATURE_MEDIANS = train_models()


def score_battery_group(df_cell: pd.DataFrame, battery_id: str) -> dict:
    g = df_cell.copy()
    g["cycle"] = pd.to_numeric(g["cycle"], errors="coerce")
    g["capacity_ah"] = pd.to_numeric(g["capacity_ah"], errors="coerce")
    g = g.dropna(subset=["cycle", "capacity_ah"]).sort_values("cycle")
    g = g.drop_duplicates(subset=["cycle"]).reset_index(drop=True)

    if len(g) < 2:
        raise ValueError(
            f"Battery '{battery_id}' needs at least 2 valid cycles with cycle and capacity_ah."
        )
    if (g["capacity_ah"] <= 0).any():
        raise ValueError(f"Battery '{battery_id}' has non-positive capacity_ah values.")

    imputed = []
    for col in ["discharge_time_s", "mean_voltage", "min_voltage", "max_temp_c", "mean_temp_c"]:
        if col not in g.columns:
            g[col] = FEATURE_MEDIANS[col]
            imputed.append(col)
        else:
            g[col] = pd.to_numeric(g[col], errors="coerce")
            if g[col].isna().all():
                g[col] = FEATURE_MEDIANS[col]
                imputed.append(col)
            elif g[col].isna().any():
                g[col] = g[col].fillna(g[col].median())

    g["cycle"] = g["cycle"].astype(int)
    g["soh_pct"] = 100.0 * g["capacity_ah"] / g["capacity_ah"].iloc[0]

    # Exact anomaly logic from process_battery.py (11-cycle rolling median, > 3 std)
    if len(g) >= 5:
        trend = g["capacity_ah"].rolling(11, center=True, min_periods=5).median()
        resid = g["capacity_ah"] - trend
        std = resid.std()
        if pd.notna(std) and std > 0:
            g["anomaly"] = (resid.abs() > 3.0 * std).astype(int)
        else:
            g["anomaly"] = 0
    else:
        g["anomaly"] = 0

    g["capacity_ah_sm"] = g["capacity_ah"].rolling(5, min_periods=1).mean()
    g["cap_slope"] = g["capacity_ah_sm"].diff(5).fillna(0.0) / 5.0

    eol_hits = g[g["capacity_ah"] <= EOL_AH]
    eol = int(eol_hits["cycle"].iloc[0]) if len(eol_hits) else None

    soh_pred = SOH_MODEL.predict(g[F_SOH])
    rul_pred = RUL_MODEL.predict(g[F_RUL])

    an_cycles = [int(c) for c in g.loc[g["anomaly"] == 1, "cycle"].tolist()]
    return {
        "battery_id": battery_id,
        "data": {
            "cyc": [int(c) for c in g["cycle"]],
            "cap": [round(float(x), 4) for x in g["capacity_ah"]],
            "an": an_cycles,
            "rp": [round(float(x), 1) for x in rul_pred],
            "sp": [round(float(x), 2) for x in soh_pred],
            "soh": [round(float(x), 2) for x in g["soh_pct"]],
            "eol": eol,
            "custom": True,
        },
        "summary": {
            "cycles": int(len(g)),
            "anomalies": len(an_cycles),
            "first_cap": round(float(g["capacity_ah"].iloc[0]), 4),
            "last_cap": round(float(g["capacity_ah"].iloc[-1]), 4),
            "final_soh": round(float(g["soh_pct"].iloc[-1]), 1),
            "predicted_final_soh": round(float(soh_pred[-1]), 1),
            "imputed_columns": imputed,
        },
    }


def parse_and_predict(payload: dict) -> dict:
    default_id = str(payload.get("battery_id") or "Custom-1").strip()[:24] or "Custom-1"
    if "csv" in payload and payload["csv"]:
        df = pd.read_csv(io.StringIO(payload["csv"]))
    elif "rows" in payload and isinstance(payload["rows"], list):
        df = pd.DataFrame(payload["rows"])
    else:
        raise ValueError("Provide either 'csv' text or 'rows' array.")

    df.columns = [str(c).strip().lower() for c in df.columns]
    if "cycle" not in df.columns or "capacity_ah" not in df.columns:
        raise ValueError("CSV/rows must include 'cycle' and 'capacity_ah' columns.")

    if "battery_id" not in df.columns or df["battery_id"].isna().all():
        df["battery_id"] = default_id
    else:
        df["battery_id"] = df["battery_id"].fillna(default_id).astype(str).str.strip()

    cells = []
    for bid, group in df.groupby("battery_id", sort=False):
        cells.append(score_battery_group(group, bid))

    return {"cells": cells}


def build_sample_csv() -> str:
    df = pd.read_csv(CSV_PATH)
    sub = df[df["battery_id"] == "B0005"].head(25).copy()
    sub["battery_id"] = "B0019_Sample"
    cols = [
        "battery_id",
        "cycle",
        "capacity_ah",
        "discharge_time_s",
        "mean_voltage",
        "min_voltage",
        "max_temp_c",
        "mean_temp_c",
    ]
    return sub[cols].to_csv(index=False)


class VoltAxisHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def send_json(self, code: int, body: dict):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self.send_json(
                200,
                {
                    "status": "ok",
                    "model": "RandomForestRegressor",
                    "features_soh": F_SOH,
                    "features_rul": F_RUL,
                },
            )
            return
        if path == "/api/sample-csv":
            csv_bytes = build_sample_csv().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header(
                "Content-Disposition", 'attachment; filename="voltaxis_sample_cell.csv"'
            )
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.end_headers()
            self.wfile.write(csv_bytes)
            return
        super().do_GET()

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/predict":
            self.send_json(404, {"error": "Endpoint not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            result = parse_and_predict(payload)
            self.send_json(200, result)
        except Exception as exc:
            self.send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"VoltAxis ML server listening on http://{host}:{port}/")
    ThreadingHTTPServer((host, port), VoltAxisHandler).serve_forever()
