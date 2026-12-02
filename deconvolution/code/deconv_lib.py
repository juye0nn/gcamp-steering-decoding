"""Spike recovery from simulated jGCaMP8m dF/F (Track C follow-up).

Movies are made exactly as tools/track_c_calcium.py makes its primary rows (8m, saturating Hill, N0 = 100,
noise rng [seed 0, variant 0, n0 100]), so the dF/F rows reproduce job 38889's numbers.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

REPO = os.environ.get("FLY_BRAIN", os.path.expanduser("~/fly-brain"))  # a victory-c/fly-brain checkout
sys.path.insert(0, os.path.join(REPO, "tools"))
import track_c  # noqa: E402
import track_c_calcium as tcc  # noqa: E402

WORK = os.environ.get("DECONV_WORK", os.path.expanduser("~/deconv-work"))  # replays, caches, results
CACHE = os.path.join(WORK, "cache")
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")
RATES = {30: tcc.T30, 10: tcc.T10}


def counts_path(run):
    return f"{REPO}/fly_brain/results/rungs/conf_{run}/v4.5_s211/trackc/counts10.npz"


def movies(run):
    """{hz: (noisy dF/F, true spikes per frame)} as (frames, riders, neurons) float32, plus site labels. Cached."""
    os.makedirs(CACHE, exist_ok=True)
    path = f"{CACHE}/{run}.npz"
    if os.path.exists(path):
        z = np.load(path)
        return {hz: (z[f"F{hz}"], z[f"S{hz}"]) for hz in RATES}, z["site"].astype(str)
    z = np.load(counts_path(run))
    counts, bin_ms = z["counts"], float(z["bin_ms"])
    F30, F10 = tcc.dff_frames(counts, bin_ms, (tcc.T30, tcc.T10), tcc.PRIMARY, True)
    rng = np.random.default_rng([0, 0, tcc.N0_PRIMARY])  # same draw order as track_c_calcium.main()
    N30 = tcc.add_noise(F30, tcc.N0_PRIMARY, tcc.T30, rng)
    N10 = tcc.add_noise(F10, tcc.N0_PRIMARY, tcc.T10, rng)
    S30 = tcc.spike_frames(counts, bin_ms, tcc.T30)
    S10 = tcc.spike_frames(counts, bin_ms, tcc.T10)
    site = z["site"].astype(str)
    np.savez(path, F30=N30, F10=N10, S30=S30, S10=S10, site=site)
    return {30: (N30, S30), 10: (N10, S10)}, site


# ---------------------------------------------------------------- classical: model-based nonnegative deconvolution

def frame_kernel(frame_ms, bin_ms=10.0, n_frames=None):
    """Linear calcium response x (spike-peak units) per frame to one spike, averaged over the bin positions in a frame.

    h[j] = mean frame value j frames after the spike's own frame (j = 0 is the spike's frame)."""
    tau_r, tau_d, _ = tcc.model(tcc.PRIMARY, True)
    ar, ad, c = tcc.kernel_gains(tau_r, tau_d)
    n_frames = n_frames or int(np.ceil(8 * tau_d / frame_ms)) + 1
    t = np.arange(int(n_frames * frame_ms) + 1, dtype=float)  # 1 ms grid from the frame start
    hs = []
    cyc = (np.arange(10) + 0.5) * bin_ms  # bin centres over one 100 ms cycle (common to 30 and 10 Hz frames)
    centres = cyc - np.floor(cyc / frame_ms + 1e-9) * frame_ms  # position inside the frame
    for s in centres:
        dt = t - np.round(s)
        x = np.where(dt >= 0, c * (ad ** dt - ar ** dt), 0.0)
        idx = np.floor(t / frame_ms + 1e-9).astype(int)
        h = np.bincount(idx, weights=x, minlength=n_frames)[:n_frames] / np.bincount(idx, minlength=n_frames)[:n_frames]
        hs.append(h)
    return np.mean(hs, 0)


def hill():
    p = tcc.PARAMS[tcc.PRIMARY]
    n, dmax = p["hill_n"], p["hill"]["dmax"]
    return n, dmax, tcc.hill_k(dmax, p["d1"], n)


def nnd(F, frame_ms, lam, iters=300, lr=0.05, batch=8192, device="cpu"):
    """argmin_{s >= 0} 0.5 ||F - g(h * s)||^2 + lam * sum(s), g the 8m Hill curve, h the frame kernel.

    F: (frames, traces). Projected Adam on log-free s, vectorised over traces. Returns s (frames, traces)."""
    n, dmax, K = hill()
    h = torch.tensor(frame_kernel(frame_ms), dtype=torch.float32)
    L = len(h)
    w = h.flip(0).view(1, 1, L)
    out = np.zeros_like(F, dtype=np.float32)
    T = F.shape[0]
    for b0 in range(0, F.shape[1], batch):
        y = torch.tensor(F[:, b0:b0 + batch].T.copy(), dtype=torch.float32).unsqueeze(1)  # (B,1,T)
        # init: crude inversion of the Hill curve, then non-negative first differences
        s = torch.full_like(y, 0.1).requires_grad_(True)
        opt = torch.optim.Adam([s], lr=lr)
        for _ in range(iters):
            x = Fn.conv1d(Fn.pad(s, (L - 1, 0)), w)
            xn = x.clamp_min(0) ** n
            pred = dmax * xn / (xn + K ** n)
            loss = 0.5 * ((pred - y) ** 2).sum() + lam * s.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                s.clamp_(min=0)
        out[:, b0:b0 + batch] = s.detach().squeeze(1).numpy().T
    return out


# ---------------------------------------------------------------- learned: small non-causal 1D CNN

class _ChanNorm(nn.Module):
    """LayerNorm over channels at each time step of a (B, C, T) tensor."""

    def __init__(self, ch):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class Deconv1D(nn.Module):
    """dF/F trace -> spike count per frame. Dilated residual stack, non-causal, Poisson rate output."""

    def __init__(self, ch=32, dilations=(1, 2, 4, 8, 16), k=5, causal=False):
        super().__init__()
        self.causal, self.k, self.dil = causal, k, dilations
        pad = (lambda d: 0) if causal else (lambda d: d * (k // 2))  # causal: left-pad in forward instead
        self.inp = nn.Conv1d(1, ch, k, padding=pad(1))
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, k, padding=pad(d), dilation=d) for d in dilations])
        # GroupNorm pools over time, which would leak the future; the causal model normalises each time step on its own
        self.norms = nn.ModuleList([_ChanNorm(ch) if causal else nn.GroupNorm(1, ch) for _ in dilations])
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):  # (B, 1, T)
        h = Fn.gelu(self.inp(Fn.pad(x, ((self.k - 1), 0)) if self.causal else x))
        for conv, nm, d in zip(self.blocks, self.norms, self.dil):
            z = Fn.pad(h, (d * (self.k - 1), 0)) if self.causal else h  # output at t sees inputs <= t only
            h = h + Fn.gelu(nm(conv(z)))
        return Fn.softplus(self.out(h))  # expected spikes per frame

    def receptive_field(self):
        return 1 + sum((b.kernel_size[0] - 1) * b.dilation[0] for b in self.blocks) + self.inp.kernel_size[0] - 1


def predict(model, F, batch=4096):
    """F (frames, traces) -> (frames, traces) predicted counts."""
    model.eval()
    out = np.zeros_like(F, dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, F.shape[1], batch):
            x = torch.tensor(F[:, b0:b0 + batch].T.copy(), dtype=torch.float32).unsqueeze(1)
            out[:, b0:b0 + batch] = model(x).squeeze(1).numpy().T
    return out


def train_cnn(train_runs, hz, steps=3000, batch=256, crop=128, seed=0, log=print, causal=False):
    """Train on (noisy dF/F, true frame counts) pairs from the given brains, all riders, both sites.

    Crops are drawn from neuron-rider traces; half the batch from traces with >= 1 spike, half from any trace."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Fs, Ss, act = [], [], []
    for run in train_runs:
        mv, _ = movies(run)
        F, S = mv[hz]
        f, r, n = F.shape
        Fs.append(F.reshape(f, r * n)); Ss.append(S.reshape(f, r * n))
        act.append(S.reshape(f, r * n).sum(0) > 0)
    model = Deconv1D(causal=causal)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    for step in range(steps):
        xb, yb = [], []
        for i in range(batch):
            k = rng.integers(len(Fs))
            pool = np.flatnonzero(act[k]) if i < batch // 2 else None
            j = rng.choice(pool) if pool is not None else rng.integers(Fs[k].shape[1])
            t0 = rng.integers(Fs[k].shape[0] - crop)
            xb.append(Fs[k][t0:t0 + crop, j]); yb.append(Ss[k][t0:t0 + crop, j])
        x = torch.tensor(np.stack(xb), dtype=torch.float32).unsqueeze(1)
        y = torch.tensor(np.stack(yb), dtype=torch.float32).unsqueeze(1)
        mu = model(x)
        loss = (mu - y * torch.log(mu + 1e-6)).mean()  # Poisson NLL up to a constant
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == steps - 1:
            log(f"  hz {hz} step {step} poisson-nll {loss.item():.4f}")
    return model


# ---------------------------------------------------------------- decoding (Victor's ridge, folds and frames)

def load_targets(trace_path, n_bins):
    import json
    trace = json.load(open(trace_path))
    log = trace["trace"]
    phi = np.array([r["state"] for r in log], dtype=np.float32)[:, :, trace["state_names"].index("phi_dot")]
    done = np.array([r["done"] for r in log], dtype=bool)
    ctrl_ms = 1000.0 * (log[1]["t"] - log[0]["t"])
    nb = min(n_bins, phi.shape[0])
    return phi[:nb], done[:nb], ctrl_ms, nb


def decode(feat, phi, done, ctrl_ms, nb, hz, site, lags=1, sd_floor=0.0):
    """Out-of-fold ridge R^2 of roll rate per site, exactly as track_c_calcium.score_row (no N90)."""
    fm = RATES[hz]
    y, ok = tcc.frame_targets(phi, done, ctrl_ms, fm, int(np.floor(nb * 10.0 / fm + 1e-9)))
    if lags > 1:
        A, Y, R = tcc.stack_lagged(feat, y, ok, fm, lags)
    else:
        A, Y, R = tcc.stack(feat, y, ok, fm)
    folds = np.array_split(np.random.default_rng(0).permutation(np.unique(R)), 5)
    res = {}
    for name in ("descending", "wing_motor"):
        m = site == name
        X = A[:, m].reshape(len(Y), -1) if lags > 1 else A[:, m]
        r2, lam = fast_cv(X, Y, R, folds, sd_floor)
        res[name] = {"r2": round(r2, 4), "lambda": lam}
    res["samples"] = int(len(Y))
    return res


# ---------------------------------------------------------------- the same ridge, with the Gram matrix shared over lambdas

class _Fit:
    def __init__(self, X, y, sd_floor=0.0):
        self.mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        sd = np.maximum(sd, sd_floor)  # recovered counts: a near-silent neuron must not be blown up by a tiny sd
        self.sd = sd
        A = (X - self.mu) / sd
        self.y0 = y.mean()
        self.G = A.T @ A
        self.b = A.T @ (y - self.y0)

    def predict(self, Xte, lam):
        w = np.linalg.solve(self.G + lam * np.eye(len(self.G)), self.b)
        return ((Xte - self.mu) / self.sd) @ w + self.y0


def fast_cv(X, y, rider, folds, sd_floor=0.0):
    """track_c.pick_lambda followed by track_c.cv_r2, same splits and penalties, one Gram matrix per split."""
    score = np.zeros(len(track_c.LAMBDAS))
    active = X.std(0) > 0
    Xa = X[:, active]
    for f in folds:
        tr_r = np.setdiff1d(np.unique(rider), f)
        inner = tr_r[::5]
        tr, va = np.isin(rider, np.setdiff1d(tr_r, inner)), np.isin(rider, inner)
        fit = _Fit(Xa[tr], y[tr], sd_floor)
        for i, lam in enumerate(track_c.LAMBDAS):
            score[i] -= ((y[va] - fit.predict(Xa[va], lam)) ** 2).sum()
    lam = float(track_c.LAMBDAS[int(np.argmax(score))])
    pred = np.zeros_like(y)
    for f in folds:
        te = np.isin(rider, f)
        pred[te] = _Fit(X[~te], y[~te], sd_floor).predict(X[te], lam)
    return float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), lam
