"""Real-time (causal) roll-rate decoding from simulated jGCaMP8m dF/F, for one brain.

Every causal decoder predicts the roll rate of frame k from frames <= k only. All rows of one frame rate are scored on
the same samples: frames from the 1 s burn-in on, with at least W-1 earlier frames, enough later frames for the
largest lookahead, and the rider still up over all of them. Ridge rows use the folds, penalty grid and inner split of
track_c.py (via deconv_lib.fast_cv); the Kalman filter and GRU use the same five folds over riders.

    python causal.py RUN [--skip-gru] [--only-spike-gru]      -> $DECONV_WORK/results/<run>_causal.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import deconv_lib as d

torch.set_num_threads(int(os.environ.get("THREADS", 2)))
W = {30: 4, 10: 2}           # frames in a ridge window (133 ms at 30 Hz, 200 ms at 10 Hz)
LOOK = {30: 3, 10: 1}        # largest lookahead, frames (100 ms in both cases)
KF_LAGS = {30: 6, 10: 2}     # roll-rate history in the Kalman state, frames (the calcium delay must fit in it)
PCS = {"descending": 64, "wing_motor": 20}
SD_FLOOR = 0.05


def sample_index(ok, fm, n_frames):
    """(frame, rider) pairs scored at this rate; ok is (frames, riders) True while the rider is up."""
    first = max(int(np.ceil(d.tcc.BURN_MS / fm - 1e-9)), W[hzof(fm)] - 1)
    ks, rs = [], []
    for k in range(first, n_frames - LOOK[hzof(fm)]):
        m = ok[k - W[hzof(fm)] + 1:k + LOOK[hzof(fm)] + 1].all(0)
        r = np.flatnonzero(m)
        ks.append(np.full(len(r), k)); rs.append(r)
    return np.concatenate(ks), np.concatenate(rs)


def hzof(fm):
    return 30 if fm < 50 else 10


def window(F, ks, rs, offsets):
    """(samples, neurons * len(offsets)) features F[k + o, r] for each offset o."""
    return np.concatenate([F[ks + o, rs] for o in offsets], axis=1).astype(np.float64)


def ridge_row(X, y, rs, folds, floor=0.0):
    r2, lam = d.fast_cv(X, y, rs, folds, floor)
    return {"r2": round(r2, 4), "lambda": lam}


def causal_inverse(F, fm):
    """Online deconvolution: invert the Hill curve, then remove the decay carried over from the previous frame.

    e_k = max(0, x_k - r x_{k-1}) with r the kernel's frame-to-frame decay; uses frames k and k-1 only."""
    n, dmax, K = d.hill()
    Fc = np.clip(F, 0.0, 0.98 * dmax)
    x = K * (Fc / (dmax - Fc)) ** (1.0 / n)
    h = d.frame_kernel(fm)
    r = h[3] / h[2]
    e = np.zeros_like(x)
    e[1:] = np.maximum(0.0, x[1:] - r * x[:-1])
    return e.astype(np.float32)


def predict_cnn(F, causal, hz):
    m = d.Deconv1D(causal=causal)
    m.load_state_dict(torch.load(f"{d.WEIGHTS}/cnn_{'causal_' if causal else ''}{hz}hz.pt"))
    f, r, n = F.shape
    return d.predict(m, F.reshape(f, -1)).reshape(f, r, n)


# ---------------------------------------------------------------- sequence decoders on per-fold PCA of dF/F

def pca_fit(Z, n):
    mu = Z.mean(0)
    U, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    V = Vt[:n].T
    sd = (Z - mu) @ V
    return mu, V, sd.std(0) + 1e-9


def kalman_fold(Fs, ys, alive, train, test, npc, lags):
    """Kalman filter with state [y_k, ..., y_{k-lags}] and observation = PCs of dF/F at frame k."""
    Z = np.concatenate([Fs[:alive[r], r] for r in train])
    mu, V, sd = pca_fit(Z, npc)
    proj = lambda r: ((Fs[:alive[r], r] - mu) @ V) / sd
    m = lags + 1
    # fit on training riders
    Xs, Zs, Xp, Xn = [], [], [], []
    for r in train:
        T = alive[r]
        if T <= m + 1:
            continue
        y = ys[:T, r]
        S = np.stack([y[m - 1 - j:T - j] for j in range(m)], 1)  # rows: frames m-1..T-1, cols: y_k, y_{k-1}, ...
        Xs.append(S); Zs.append(proj(r)[m - 1:])
        Xp.append(S[:-1]); Xn.append(S[1:, 0])
    X, Zo = np.concatenate(Xs), np.concatenate(Zs)
    Xa = np.c_[X, np.ones(len(X))]
    Hc = np.linalg.lstsq(Xa, Zo, rcond=None)[0]
    H, c = Hc[:-1].T, Hc[-1]
    Rn = np.cov((Zo - Xa @ Hc).T) + 1e-6 * np.eye(npc)
    P_, N_ = np.concatenate(Xp), np.concatenate(Xn)
    a = np.linalg.lstsq(P_, N_, rcond=None)[0]
    q = np.var(N_ - P_ @ a)
    A = np.zeros((m, m)); A[0] = a; A[1:, :-1] = np.eye(m - 1)
    Q = np.zeros((m, m)); Q[0, 0] = q
    x0 = np.full(m, X[:, 0].mean()); P0 = np.eye(m) * X[:, 0].var()
    out = {}
    Ri = None
    for r in test:
        T = alive[r]
        Zt = proj(r)
        x, P = x0.copy(), P0.copy()
        pred = np.zeros(T)
        for k in range(T):
            if k:
                x = A @ x; P = A @ P @ A.T + Q
            S = H @ P @ H.T + Rn
            G = np.linalg.solve(S, H @ P).T
            x = x + G @ (Zt[k] - H @ x - c)
            P = (np.eye(m) - G @ H) @ P
            pred[k] = x[0]
        out[r] = pred
    return out


class _GRU(nn.Module):
    def __init__(self, n_in, hid=64):
        super().__init__()
        self.gru = nn.GRU(n_in, hid, batch_first=True)
        self.out = nn.Linear(hid, 1)

    def forward(self, x):
        return self.out(self.gru(x)[0]).squeeze(-1)


def gru_fold(Fs, ys, alive, train, test, npc, first, epochs=200, seed=0):
    """One-layer causal GRU on PCs of dF/F; the epoch is picked on an inner split of the training riders."""
    torch.manual_seed(seed)
    Z = np.concatenate([Fs[:alive[r], r] for r in train])
    mu, V, sd = pca_fit(Z, npc)
    T = Fs.shape[0]
    def seqs(rs):
        x = np.zeros((len(rs), T, npc), np.float32); y = np.zeros((len(rs), T), np.float32); w = np.zeros((len(rs), T), np.float32)
        for i, r in enumerate(rs):
            a = alive[r]
            x[i, :a] = ((Fs[:a, r] - mu) @ V) / sd; y[i, :a] = ys[:a, r]; w[i, first:a] = 1
        return torch.tensor(x), torch.tensor(y), torch.tensor(w)
    inner = train[::5]
    fit = np.setdiff1d(train, inner)
    ysd = float(np.concatenate([ys[first:alive[r], r] for r in fit]).std())
    xf, yf, wf = seqs(fit); xv, yv, wv = seqs(inner); xt, _, _ = seqs(test)
    net = _GRU(npc)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    best, best_state = np.inf, None
    for ep in range(epochs):
        net.train()
        loss = (((net(xf) - yf / ysd) ** 2) * wf).sum() / wf.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if ep % 5 == 4:
            net.eval()
            with torch.no_grad():
                v = float((((net(xv) - yv / ysd) ** 2) * wv).sum() / wv.sum())
            if v < best:
                best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        p = net(xt).numpy() * ysd
    return {r: p[i, :alive[r]] for i, r in enumerate(test)}


def sequence_row(kind, F, y_fr, ok, ks, rs, folds, site_mask, hz):
    Fs = F[:, :, site_mask].astype(np.float64)
    alive = ok.sum(0)  # ok is a prefix: the rider is up until it falls
    first = int(np.ceil(d.tcc.BURN_MS / d.RATES[hz] - 1e-9))
    pred = np.full(len(ks), np.nan)
    npc = min(PCS["descending" if site_mask.sum() > 100 else "wing_motor"], site_mask.sum())
    riders = np.unique(rs)
    for f in folds:
        train = np.setdiff1d(riders, f)
        if kind == "kalman":
            out = kalman_fold(Fs, y_fr, alive, train, f, npc, KF_LAGS[hz])
        else:
            out = gru_fold(Fs, y_fr, alive, train, f, npc, first)
        for r, p in out.items():
            sel = rs == r
            pred[sel] = p[ks[sel]]
    y = y_fr[ks, rs]
    return {"r2": round(float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4)}


def main():
    run = sys.argv[1]
    skip_gru = "--skip-gru" in sys.argv
    only_spike_gru = "--only-spike-gru" in sys.argv  # add the spike-GRU row to an existing result file
    mv, site = d.movies(run)
    rec = dict(np.load(f"{d.CACHE}/{run}_rec.npz"))
    phi, done, ctrl_ms, nb = d.load_targets(f"{d.WORK}/replays/{run}/trace.json", 1500)
    out = {"run": run, "W": W, "lookahead_max": LOOK, "rows": []}
    for hz in (30, 10):
        fm = d.RATES[hz]
        F, S = mv[hz]
        n_f = int(np.floor(nb * 10.0 / fm + 1e-9))
        y_fr, ok = d.tcc.frame_targets(phi, done, ctrl_ms, fm, n_f)
        F, S = F[:n_f], S[:n_f]
        ks, rs = sample_index(ok, fm, n_f)
        y = y_fr[ks, rs]
        folds = np.array_split(np.random.default_rng(0).permutation(np.unique(rs)), 5)
        feats0 = {"spikes": (S, 0.0), "dff": (F, 0.0), "cnn_offline": (rec[f"cnn{hz}"][:n_f], SD_FLOOR),
                  "inverse_causal": (causal_inverse(F, fm), SD_FLOOR),
                  "cnn_causal": (predict_cnn(F, True, hz), SD_FLOOR)}
        def emit(row):
            row = dict(rate_hz=hz, samples=int(len(y)), **row)
            out["rows"].append(row); print(json.dumps(row), flush=True)
        for name, (X3, floor) in ({} if only_spike_gru else feats0).items():
            t = time.time()
            row = {"features": name, "window": [0, 0], "causal": name != "cnn_offline"}
            for s in ("descending", "wing_motor"):
                row[s] = ridge_row(window(X3[:, :, site == s], ks, rs, [0]), y, rs, folds, floor)
            emit(dict(row, seconds=round(time.time() - t)))
        # ridge on a window of W frames that ends `look` frames after the target frame: look = 0 is causal
        for name, X3 in (() if only_spike_gru else (("dff", F), ("spikes", S))):
            looks = range(LOOK[hz] + 1) if name == "dff" else [0]
            for look in looks:
                t = time.time()
                offs = list(range(look - W[hz] + 1, look + 1))
                row = {"features": f"{name}_window", "window": [offs[0], offs[-1]], "lookahead_frames": look,
                       "lookahead_ms": round(look * fm, 1), "causal": look == 0}
                for s in ("descending", "wing_motor"):
                    row[s] = ridge_row(window(X3[:, :, site == s], ks, rs, offs), y, rs, folds)
                emit(dict(row, seconds=round(time.time() - t)))
        seqs = [("dff", F, "kalman")] + ([] if skip_gru else [("dff", F, "gru"), ("spikes", S, "gru")])
        if only_spike_gru:
            seqs = [("spikes", S, "gru")]
        for name, X3, kind in seqs:  # the spike GRU is the causal ceiling for a decoder with a long memory
            t = time.time()
            row = {"features": f"{name}_{kind}", "causal": True}
            for s in ("descending", "wing_motor"):
                row[s] = sequence_row(kind, X3.astype(np.float32), y_fr, ok, ks, rs, folds, site == s, hz)
            emit(dict(row, seconds=round(time.time() - t)))
    os.makedirs(f"{d.WORK}/results", exist_ok=True)
    path = f"{d.WORK}/results/{run}_causal.json"
    if only_spike_gru:
        old = json.load(open(path))
        old["rows"] = [r for r in old["rows"] if r["features"] != "spikes_gru"] + out["rows"]
        out = old
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
