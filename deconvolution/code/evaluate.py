"""Decode roll rate from true spikes, raw dF/F, lagged dF/F, NND- and CNN-recovered spikes for one brain."""
import json, os, sys, time, numpy as np, deconv_lib as d
run = sys.argv[1]
lag_rows = '--no-lags' not in sys.argv
mv, site = d.movies(run)
rec = dict(np.load(f'{d.CACHE}/{run}_rec.npz'))
phi, done, ctrl_ms, nb = d.load_targets(f'{d.WORK}/replays/{run}/trace.json', 1500)
LAGS = {30: 4, 10: 2}
SD_FLOOR = 0.05  # spikes per frame; see deconv_lib._Fit

def recovery_corr(est, S, m):
    """Per-trace Pearson r between recovered and true frame counts, neurons of site m with >= 1 spike, all riders."""
    f = S.shape[0]
    a, b = est[:, :, m].reshape(f, -1).astype(np.float64), S[:, :, m].reshape(f, -1).astype(np.float64)
    keep = b.sum(0) > 0
    a, b = a[:, keep] - a[:, keep].mean(0), b[:, keep] - b[:, keep].mean(0)
    r = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-12)
    return {"median": round(float(np.median(r)), 4), "q25_q75": [round(float(x), 4) for x in np.percentile(r, [25, 75])], "traces": int(keep.sum())}

out = {"run": run, "rows": []}
for hz in (30, 10):
    F, S = mv[hz]
    feats = {"spikes": S, "dff": F, "nnd": rec.get(f"nnd{hz}"), "cnn": rec.get(f"cnn{hz}")}
    for name, X in feats.items():
        if X is None:
            continue
        t = time.time()
        row = {"features": name, "rate_hz": hz, "lags": 1, **d.decode(X, phi, done, ctrl_ms, nb, hz, site, sd_floor=SD_FLOOR if name in ("nnd", "cnn") else 0.0)}
        if name in ("dff", "nnd", "cnn"):
            row["recovery_r"] = {s: recovery_corr(X, S, site == s) for s in ("descending", "wing_motor")}
        out["rows"].append(row); print(json.dumps(row), f"{time.time()-t:.0f}s", flush=True)
    if lag_rows:
        t = time.time()
        row = {"features": "dff", "rate_hz": hz, "lags": LAGS[hz], **d.decode(F, phi, done, ctrl_ms, nb, hz, site, LAGS[hz])}
        out["rows"].append(row); print(json.dumps(row), f"{time.time()-t:.0f}s", flush=True)
os.makedirs(f'{d.WORK}/results', exist_ok=True)
json.dump(out, open(f'{d.WORK}/results/{run}.json', 'w'), indent=1)
