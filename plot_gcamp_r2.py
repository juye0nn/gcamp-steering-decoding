#!/usr/bin/env python3
"""R² of a ridge roll-rate decoder: spikes vs simulated jGCaMP8m dF/F, at 10 and 30 Hz.

Reads the confirmatory Track C calcium results from the fly-brain project (victory-c/fly-brain,
tools/track_c_calcium.py, job 38889), copied into data/track_c_confirmatory/, and draws one figure:
  top row:    R0 (real wiring), R² vs frame rate, descending (DN) and wing-motor (WM) sites
  bottom row: the same comparison at 30 Hz along the wiring ladder R0 -> R5 (preview of figure row c)
Usage: python plot_gcamp_r2.py [DATA_DIR] [OUT_PREFIX]
  defaults: data/track_c_confirmatory figures/gcamp_r2_vs_framerate
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
cdir = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "data/track_c_confirmatory"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here / "figures/gcamp_r2_vs_framerate"
BRAINS = [("R0", ["r0"]), ("R1", ["r1_s3", "r1_s4", "r1_s5"]), ("R2", ["r2_s3", "r2_s4", "r2_s5"]),
          ("R3", ["r3_s3", "r3_s4", "r3_s5"]), ("R3.5", ["r35_s1_w0.47_cpu"]), ("R4", ["r4_s1_w1.2_cpu"]),
          ("R5", ["r5_s1_w2_cpu"])]
SITES = [("descending", "Descending neurons (1,314)"), ("wing_motor", "Wing-motor neurons (67)")]
C_SPK, C_CA, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"

def pick(rows, rate, kind, n0=100, variant="8m", sat=True):
    for r in rows:
        if r["rate_hz"] != rate or r["kind"] != kind:
            continue
        if kind == "spikes" or (r["variant"] == variant and r["saturation"] == sat and r["n0"] == n0
                                and r["acquisition"] == "own"):
            return r
    raise KeyError((rate, kind, n0))

def r2(rows, rate, kind, site, **kw):
    return pick(rows, rate, kind, **kw)["sites"][site]["r2_all"]

load = lambda stem: json.load(open(cdir / f"{stem}_calcium.json"))["rows"]
values = {"source": "victory-c/fly-brain fly_brain/results/track_c/confirmatory (job 38889)", "r0": {}, "ladder_30hz": {}}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.9), constrained_layout=True)
fig.suptitle("Calcium blur, not frame rate, limits how well a microscope could read steering", x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)

# Top row: R0, R² vs frame rate
r0 = load("r0")
rates = [10, 30]
for j, (site, title) in enumerate(SITES):
    a = ax[0, j]
    spk = [r2(r0, f, "spikes", site) for f in rates]
    ca = [r2(r0, f, "calcium", site) for f in rates]
    lo = [min(r2(r0, f, "calcium", site, n0=n) for n in (30, 300)) for f in rates]
    hi = [max(r2(r0, f, "calcium", site, n0=n) for n in (30, 300)) for f in rates]
    a.fill_between(rates, lo, hi, color=C_CA, alpha=0.18, lw=0)
    a.plot(rates, spk, "-o", color=C_SPK, lw=2, ms=7, mec="white", mew=1.5, label="Spike counts")
    a.plot(rates, ca, "-o", color=C_CA, lw=2, ms=7, mec="white", mew=1.5, label="jGCaMP8m dF/F")
    for x, y in zip(rates, spk): a.annotate(f"{y:.2f}", (x, y), (0, 7), textcoords="offset points", ha="center", color=INK)
    for x, y in zip(rates, ca): a.annotate(f"{y:.2f}", (x, y), (0, -14), textcoords="offset points", ha="center", color=INK)
    a.set_xticks(rates, ["10 Hz\n(100 ms)", "30 Hz\n(33 ms)"]); a.set_xlim(6, 34); a.set_ylim(0, 1.05)
    a.set_ylabel("Cross-validated R², roll rate"); a.set_title(f"R0 real wiring: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)
    values["r0"][site] = {"spikes": dict(zip(rates, spk)), "gcamp8m_n0_100": dict(zip(rates, ca)),
                          "gcamp8m_n0_30_300_range": {f: [l, h] for f, l, h in zip(rates, lo, hi)}}
ax[0, 0].legend(frameon=False, loc="lower left")

# Bottom row: ladder at 30 Hz
for j, (site, title) in enumerate(SITES):
    a = ax[1, j]
    values["ladder_30hz"][site] = {}
    means = ([], [])
    for i, (name, stems) in enumerate(BRAINS):
        s = [r2(load(st), 30, "spikes", site) for st in stems]
        c = [r2(load(st), 30, "calcium", site) for st in stems]
        values["ladder_30hz"][site][name] = {"draws": stems, "spikes": s, "gcamp8m": c}
        for k, (vals, col, dx) in enumerate(((s, C_SPK, -0.12), (c, C_CA, 0.12))):
            a.scatter([i + dx] * len(vals), vals, color=col, s=14, alpha=0.45, lw=0, zorder=2)
            m = sum(vals) / len(vals)
            a.scatter([i + dx], [m], color=col, s=55, edgecolor="white", lw=1.5, zorder=4,
                      label=(("Spike counts", "jGCaMP8m dF/F")[k]) if i == 0 else None)
            means[k].append((i + dx, m))
    for k, col in enumerate((C_SPK, C_CA)):
        a.plot(*zip(*means[k]), color=col, lw=1.5, alpha=0.7, zorder=3)
    a.set_xticks(range(len(BRAINS)), [b for b, _ in BRAINS]); a.set_ylim(0, 1.05)
    a.set_xlabel("Wiring ladder (real wiring  →  random)")
    a.set_ylabel("Cross-validated R², 30 Hz")
    a.set_title(f"Along the ladder: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)
ax[1, 0].legend(frameon=False, loc="lower left")
fig.text(0.01, -0.02, "Ridge regression from all site neurons (current frame only, no history) to bike roll rate, 48 riders, 15 s replays, 5-fold CV by rider, "
         "first 1 s dropped. Shaded band: photon budget N0 = 30 to 300 per neuron per 33 ms frame (line: N0 = 100).\n"
         "R1 to R3: three scrambled draws each (small dots), mean as large dot. Data: victory-c/fly-brain, Track C confirmatory run (job 38889).",
         fontsize=7.5, color=INK2, va="top")
for ext in ("png", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
json.dump(values, open(f"{out}.json", "w"), indent=1)
print("wrote", out)
