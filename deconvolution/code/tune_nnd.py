import numpy as np, time, torch, deconv_lib as d
torch.set_num_threads(2)
mv, site = d.movies('r1_s4')
rng = np.random.default_rng(1)
for hz in (30, 10):
    F, S = mv[hz]; f, r, n = F.shape
    F2, S2 = F.reshape(f, -1), S.reshape(f, -1)
    act = np.flatnonzero(S2.sum(0) > 0); pick = rng.choice(act, 2000, replace=False)
    Fp, Sp = F2[:, pick], S2[:, pick]
    def corr(a, b):
        a = a - a.mean(0); b = b - b.mean(0)
        return np.nanmedian((a*b).sum(0) / np.sqrt((a*a).sum(0)*(b*b).sum(0)+1e-12))
    print(hz, 'raw dF/F corr with spikes', round(corr(Fp, Sp), 3), flush=True)
    for lam in (0.0, 0.01, 0.03, 0.1):
        t = time.time(); s = d.nnd(Fp, d.RATES[hz], lam, iters=300)
        print(hz, lam, 'nnd corr', round(corr(s, Sp), 3), 'mse', round(float(((s-Sp)**2).mean()),4), f'{time.time()-t:.0f}s', flush=True)
