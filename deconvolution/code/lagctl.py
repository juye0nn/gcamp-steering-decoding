import json, sys, time, numpy as np, deconv_lib as d
run = sys.argv[1]
mv, site = d.movies(run)
phi, done, ctrl_ms, nb = d.load_targets(f'{d.WORK}/replays/{run}/trace.json', 1500)
out = []
for hz, lags in ((10, 2), (30, 4)):
    t = time.time()
    row = {"features": "dff", "rate_hz": hz, "lags": lags, **d.decode(mv[hz][0], phi, done, ctrl_ms, nb, hz, site, lags)}
    out.append(row); print(json.dumps(row), f"{time.time()-t:.0f}s", flush=True)
json.dump(out, open(f'{d.WORK}/results/{run}_lags.json', 'w'), indent=1)
