import json
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

U = os.environ.get('NASA_MAT_DIR', '/mnt/user-data/uploads/')
OUT_DIR = os.environ.get('OUTPUT_DIR', '.')
EOL = 1.4

rows = []
for b in ['B0005', 'B0006', 'B0007', 'B0018']:
    cyc = sio.loadmat(os.path.join(U, f'{b}.mat'), simplify_cells=True)[b]['cycle']
    k = 0
    for c in cyc:
        if c['type'] != 'discharge':
            continue
        k += 1
        d = c['data']
        v = np.atleast_1d(d['Voltage_measured'])
        t = np.atleast_1d(d['Temperature_measured'])
        tm = np.atleast_1d(d['Time'])
        rows.append(
            dict(
                battery_id=b,
                cycle=k,
                capacity_ah=float(np.ravel(d['Capacity'])[0]),
                discharge_time_s=float(tm[-1]),
                mean_voltage=float(v.mean()),
                min_voltage=float(v.min()),
                max_temp_c=float(t.max()),
                mean_temp_c=float(t.mean()),
            )
        )

df = pd.DataFrame(rows)
df = df.dropna().drop_duplicates(['battery_id', 'cycle'])
df['soh_pct'] = df.groupby('battery_id').capacity_ah.transform(lambda s: 100 * s / s.iloc[0])


# Anomaly: residual from rolling median trend (> 3 std)
def resid(s):
    return s - s.rolling(11, center=True, min_periods=5).median()


df['resid'] = df.groupby('battery_id').capacity_ah.transform(resid)
df['anomaly'] = 0
for b, g in df.groupby('battery_id'):
    r = g.resid
    thr = 3 * r.std()
    df.loc[g.index, 'anomaly'] = (np.abs(r) > thr).astype(int)


# RUL labels
def eol_cycle(g):
    h = g[g.capacity_ah <= EOL]
    return int(h.cycle.iloc[0]) if len(h) else None


eol = {b: eol_cycle(g) for b, g in df.groupby('battery_id')}
df['rul'] = df.apply(lambda r: (eol[r.battery_id] - r.cycle) if eol[r.battery_id] else np.nan, axis=1)

# Smoothed features
for c in ['capacity_ah', 'discharge_time_s', 'mean_voltage', 'max_temp_c']:
    df[c + '_sm'] = df.groupby('battery_id')[c].transform(lambda s: s.rolling(5, min_periods=1).mean())
df['cap_slope'] = df.groupby('battery_id').capacity_ah_sm.transform(lambda s: s.diff(5).fillna(0) / 5)

F_soh = ['cycle', 'discharge_time_s', 'mean_voltage', 'min_voltage', 'max_temp_c', 'mean_temp_c']
F_rul = F_soh + ['capacity_ah_sm', 'cap_slope']
out = {'eol': eol, 'metrics': {}}
bats = ['B0005', 'B0006', 'B0007', 'B0018']

# SOH: leave-one-battery-out RF (no capacity feature)
soh_res = []
df['soh_pred'] = np.nan
for h in bats:
    tr = df[df.battery_id != h]
    te = df[df.battery_id == h]
    m = RandomForestRegressor(300, random_state=42, min_samples_leaf=2).fit(tr[F_soh], tr.soh_pct)
    p = m.predict(te[F_soh])
    df.loc[te.index, 'soh_pred'] = p
    soh_res.append(dict(battery=h, mae=mean_absolute_error(te.soh_pct, p), r2=r2_score(te.soh_pct, p)))
out['metrics']['soh_rf'] = soh_res

# Baseline: linear regression on cycle
lr = []
for h in bats:
    tr = df[df.battery_id != h]
    te = df[df.battery_id == h]
    p = LinearRegression().fit(tr[['cycle']], tr.soh_pct).predict(te[['cycle']])
    lr.append(dict(battery=h, mae=mean_absolute_error(te.soh_pct, p), r2=r2_score(te.soh_pct, p)))
out['metrics']['soh_linear_baseline'] = lr

# RUL leave-one-out among batteries that reach EOL
rul_res = []
df['rul_pred'] = np.nan
ok = [b for b in bats if eol[b]]
for h in ok:
    tr = df[(df.battery_id != h) & df.rul.notna()]
    te = df[df.battery_id == h]
    m = RandomForestRegressor(300, random_state=42, min_samples_leaf=3).fit(tr[F_rul], tr.rul)
    p = m.predict(te[F_rul])
    df.loc[te.index, 'rul_pred'] = p
    mk = te.rul >= 0
    rul_res.append(dict(battery=h, mae=mean_absolute_error(te.rul[mk], p[mk.values]), r2=r2_score(te.rul[mk], p[mk.values])))
out['metrics']['rul_rf'] = rul_res

# Final RUL model for B0007 (censored, no label): predict only
m = RandomForestRegressor(300, random_state=42, min_samples_leaf=3).fit(
    df[df.rul.notna()][F_rul], df[df.rul.notna()].rul
)
mk = df.battery_id == 'B0007'
df.loc[mk, 'rul_pred'] = m.predict(df[mk][F_rul])
imp = dict(zip(F_rul, map(float, m.feature_importances_)))
out['metrics']['rul_feature_importance'] = imp
out['anomalies'] = {b: int(g.anomaly.sum()) for b, g in df.groupby('battery_id')}
out['cycles'] = {b: int(len(g)) for b, g in df.groupby('battery_id')}
out['first_last'] = {
    b: [round(g.capacity_ah.iloc[0], 4), round(g.capacity_ah.iloc[-1], 4), round(g.soh_pct.iloc[-1], 2)]
    for b, g in df.groupby('battery_id')
}

df.round(5).to_csv(os.path.join(OUT_DIR, 'battery_cleaned.csv'), index=False)
js = {
    b: {
        'c': g.cycle.tolist(),
        'cap': g.capacity_ah.round(4).tolist(),
        'soh': g.soh_pct.round(2).tolist(),
        'an': g.anomaly.tolist(),
        'sp': g.soh_pred.round(2).tolist(),
        'rp': [None if pd.isna(x) else round(x, 1) for x in g.rul_pred],
        'rul': [None if pd.isna(x) else int(x) for x in g.rul],
        'temp': g.max_temp_c.round(2).tolist(),
    }
    for b, g in df.groupby('battery_id')
}
with open(os.path.join(OUT_DIR, 'data.json'), 'w') as f:
    json.dump(js, f, separators=(',', ':'))
with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
    json.dump(out, f, indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
