"""Recover spikes for one brain with both methods and cache them: $DECONV_WORK/cache/<run>_rec.npz"""
import os, sys, time, numpy as np, torch, deconv_lib as d
torch.set_num_threads(int(os.environ.get('THREADS', 2)))
LAM = {30: 0.0, 10: 0.01}
run, what = sys.argv[1], sys.argv[2:]  # what: nnd and/or cnn
path = f'{d.CACHE}/{run}_rec.npz'
have = dict(np.load(path)) if os.path.exists(path) else {}
mv, site = d.movies(run)
for hz in (30, 10):
    F, S = mv[hz]; f, r, n = F.shape
    if 'nnd' in what and f'nnd{hz}' not in have:
        t = time.time(); have[f'nnd{hz}'] = d.nnd(F.reshape(f, -1), d.RATES[hz], LAM[hz]).reshape(f, r, n)
        print(run, hz, 'nnd', f'{time.time()-t:.0f}s', flush=True)
    if 'cnn' in what and f'cnn{hz}' not in have:
        m = d.Deconv1D(); m.load_state_dict(torch.load(f'{d.WEIGHTS}/cnn_{hz}hz.pt'))
        t = time.time(); have[f'cnn{hz}'] = d.predict(m, F.reshape(f, -1)).reshape(f, r, n)
        print(run, hz, 'cnn', f'{time.time()-t:.0f}s', flush=True)
    np.savez(path, **have)
