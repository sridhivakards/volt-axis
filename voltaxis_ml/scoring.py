import csv
import gzip
import io
import json
import math
import os
import statistics
import struct
import urllib.error
import urllib.request

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rf_models.json.gz")
_CACHE = None

OPT_COLS = ["discharge_time_s", "mean_voltage", "min_voltage", "max_temp_c", "mean_temp_c"]


def _load_artifact() -> dict:
    global _CACHE
    if _CACHE is None:
        with gzip.open(_MODEL_PATH, "rb") as f:
            _CACHE = json.loads(f.read().decode("utf-8"))
    return _CACHE


def _to_float32(val: float) -> float:
    """Match scikit-learn internal float32 input casting before tree threshold comparison."""
    return struct.unpack("f", struct.pack("f", float(val)))[0]


def _predict_forest(trees: list, rows: list) -> list:
    n_trees = float(len(trees))
    preds = []
    for row in rows:
        x32 = [_to_float32(v) for v in row]
        total = 0.0
        for left, right, feat, thresh, val in trees:
            node = 0
            while left[node] != -1:
                if x32[feat[node]] <= thresh[node]:
                    node = left[node]
                else:
                    node = right[node]
            total += val[node]
        preds.append(total / n_trees)
    return preds


def _parse_num(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = str(val).strip()
    if not s or s.lower() in ("nan", "na", "null", "none"):
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _score_battery_group(raw_rows: list, columns: set, battery_id: str, artifact: dict) -> dict:
    medians = artifact["medians"]
    eol_ah = float(artifact["eol_ah"])

    # Parse cycle & capacity_ah, drop missing, sort by cycle, deduplicate keeping first
    parsed = []
    for r in raw_rows:
        cyc = _parse_num(r.get("cycle"))
        cap = _parse_num(r.get("capacity_ah"))
        if cyc is None or cap is None:
            continue
        parsed.append((cyc, cap, r))

    parsed.sort(key=lambda item: item[0])
    seen_cycles = set()
    deduped = []
    for cyc, cap, r in parsed:
        if cyc in seen_cycles:
            continue
        seen_cycles.add(cyc)
        deduped.append((int(cyc), cap, r))

    if len(deduped) < 2:
        raise ValueError(
            f"Battery '{battery_id}' needs at least 2 valid cycles with cycle and capacity_ah."
        )
    if any(cap <= 0 for _, cap, _ in deduped):
        raise ValueError(f"Battery '{battery_id}' has non-positive capacity_ah values.")

    n = len(deduped)
    cycles = [c for c, _, _ in deduped]
    caps = [cap for _, cap, _ in deduped]

    # Optional columns with median fallback matching server.py
    imputed = []
    feat_cols = {}
    for col in OPT_COLS:
        if col not in columns:
            feat_cols[col] = [medians[col]] * n
            imputed.append(col)
        else:
            vals = [_parse_num(r.get(col)) for _, _, r in deduped]
            non_null = [v for v in vals if v is not None]
            if not non_null:
                feat_cols[col] = [medians[col]] * n
                imputed.append(col)
            elif len(non_null) < n:
                col_med = statistics.median(non_null)
                feat_cols[col] = [col_med if v is None else v for v in vals]
            else:
                feat_cols[col] = vals

    cap0 = caps[0]
    soh_pct = [100.0 * c / cap0 for c in caps]

    # Exact anomaly logic (11-cycle centered rolling median, min_periods=5, > 3 * sample std)
    if n >= 5:
        resids = []
        for i in range(n):
            lo = max(0, i - 5)
            hi = min(n, i + 6)
            if hi - lo >= 5:
                resids.append(caps[i] - statistics.median(caps[lo:hi]))
            else:
                resids.append(None)
        valid_resids = [r for r in resids if r is not None]
        std = statistics.stdev(valid_resids) if len(valid_resids) >= 2 else 0.0
        if std > 0.0:
            anomalies = [1 if (r is not None and abs(r) > 3.0 * std) else 0 for r in resids]
        else:
            anomalies = [0] * n
    else:
        anomalies = [0] * n

    cap_sm = []
    for i in range(n):
        lo = max(0, i - 4)
        win = caps[lo : i + 1]
        cap_sm.append(sum(win) / len(win))

    cap_slope = []
    for i in range(n):
        if i < 5:
            cap_slope.append(0.0)
        else:
            cap_slope.append((cap_sm[i] - cap_sm[i - 5]) / 5.0)

    eol = None
    for cyc, cap in zip(cycles, caps):
        if cap <= eol_ah:
            eol = cyc
            break

    soh_inputs = [
        [
            cycles[i],
            feat_cols["discharge_time_s"][i],
            feat_cols["mean_voltage"][i],
            feat_cols["min_voltage"][i],
            feat_cols["max_temp_c"][i],
            feat_cols["mean_temp_c"][i],
        ]
        for i in range(n)
    ]
    rul_inputs = [soh_inputs[i] + [cap_sm[i], cap_slope[i]] for i in range(n)]

    soh_pred = _predict_forest(artifact["soh_trees"], soh_inputs)
    rul_pred = _predict_forest(artifact["rul_trees"], rul_inputs)
    an_cycles = [cycles[i] for i in range(n) if anomalies[i] == 1]

    cell_payload = {
        "battery_id": battery_id,
        "data": {
            "cyc": cycles,
            "cap": [round(float(x), 4) for x in caps],
            "an": an_cycles,
            "rp": [round(float(x), 1) for x in rul_pred],
            "sp": [round(float(x), 2) for x in soh_pred],
            "soh": [round(float(x), 2) for x in soh_pct],
            "eol": eol,
            "custom": True,
        },
        "summary": {
            "cycles": n,
            "anomalies": len(an_cycles),
            "first_cap": round(float(caps[0]), 4),
            "last_cap": round(float(caps[-1]), 4),
            "final_soh": round(float(soh_pct[-1]), 1),
            "predicted_final_soh": round(float(soh_pred[-1]), 1),
            "imputed_columns": imputed,
        },
    }

    db_rows = [
        {
            "battery_id": battery_id,
            "cycle": cycles[i],
            "capacity_ah": round(float(caps[i]), 6),
            "discharge_time_s": round(float(feat_cols["discharge_time_s"][i]), 4),
            "mean_voltage": round(float(feat_cols["mean_voltage"][i]), 6),
            "min_voltage": round(float(feat_cols["min_voltage"][i]), 6),
            "max_temp_c": round(float(feat_cols["max_temp_c"][i]), 4),
            "mean_temp_c": round(float(feat_cols["mean_temp_c"][i]), 4),
            "soh_pct": round(float(soh_pct[i]), 4),
            "anomaly": anomalies[i],
            "capacity_ah_sm": round(float(cap_sm[i]), 6),
            "cap_slope": round(float(cap_slope[i]), 6),
            "soh_pred": round(float(soh_pred[i]), 4),
            "rul_pred": round(float(rul_pred[i]), 4),
        }
        for i in range(n)
    ]

    return cell_payload, db_rows


def _persist_to_supabase(all_rows: list) -> bool:
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key or not all_rows:
        return False
    endpoint = f"{url}/rest/v1/discharge_cycles?on_conflict=battery_id,cycle"
    body = json.dumps(all_rows).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError):
        return False


def parse_and_predict(payload: dict) -> dict:
    artifact = _load_artifact()
    default_id = str(payload.get("battery_id") or "Custom-1").strip()[:24] or "Custom-1"

    rows = []
    columns = set()
    if payload.get("csv"):
        reader = csv.DictReader(io.StringIO(str(payload["csv"])))
        if not reader.fieldnames:
            raise ValueError("CSV/rows must include 'cycle' and 'capacity_ah' columns.")
        col_map = {orig: str(orig).strip().lower() for orig in reader.fieldnames if orig is not None}
        columns = set(col_map.values())
        for raw_row in reader:
            rows.append({col_map[k]: v for k, v in raw_row.items() if k in col_map})
    elif isinstance(payload.get("rows"), list):
        for raw_row in payload["rows"]:
            if not isinstance(raw_row, dict):
                continue
            norm = {str(k).strip().lower(): v for k, v in raw_row.items()}
            columns.update(norm.keys())
            rows.append(norm)
    else:
        raise ValueError("Provide either 'csv' text or 'rows' array.")

    if "cycle" not in columns or "capacity_ah" not in columns:
        raise ValueError("CSV/rows must include 'cycle' and 'capacity_ah' columns.")

    # Group by battery_id preserving first-seen order (like pandas groupby(..., sort=False))
    groups = {}
    group_order = []
    for row in rows:
        bid_raw = row.get("battery_id")
        bid = str(bid_raw).strip() if (bid_raw is not None and str(bid_raw).strip()) else default_id
        if bid not in groups:
            groups[bid] = []
            group_order.append(bid)
        groups[bid].append(row)

    cells = []
    db_rows = []
    for bid in group_order:
        cell_res, cell_db_rows = _score_battery_group(groups[bid], columns, bid, artifact)
        cells.append(cell_res)
        db_rows.extend(cell_db_rows)

    persisted = _persist_to_supabase(db_rows)
    return {"cells": cells, "persisted": persisted}


def get_sample_csv() -> str:
    return _load_artifact()["sample_csv"]


def get_health_info() -> dict:
    artifact = _load_artifact()
    return {
        "status": "ok",
        "model": "RandomForestRegressor",
        "features_soh": artifact["features_soh"],
        "features_rul": artifact["features_rul"],
        "supabase_configured": bool(
            os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        ),
    }
