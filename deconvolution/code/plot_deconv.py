#!/usr/bin/env python3
"""Roll-rate R² from spikes recovered out of simulated jGCaMP8m dF/F (Track C follow-up).

Reads results/<run>.json and results/<run>_lags.json written by evaluate.py / lagctl.py and draws:
  top row:    R0, descending (DN) and wing-motor (WM) sites, R² by readout at 30 and 10 Hz
  bottom row: DN and WM at 30 Hz along the wiring ladder (the brains that have been replayed)
Usage: python plot_deconv.py RESULTS_DIR OUT_PREFIX
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = Path(sys.argv[1]), Path(sys.argv[2])
LADDER = [("R0", "r0"), ("R1", "r1_s3"), ("R2", "r2_s3"), ("R3", "r3_s3"), ("R3.5", "r35_s1_w0.47_cpu"),
          ("R4", "r4_s1_w1.2_cpu"), ("R5", "r5_s1_w2_cpu")]
SITES = [("descending", "Descending neurons (1,314)"), ("wing_motor", "Wing-motor neurons (67)")]
# readout key -> (label, colour); spikes is the reference, drawn in ink
READ = [("spikes", "True spikes", "#191919"), ("dff", "Raw dF/F", "#f47230"),
        ("dff_lag", "dF/F + next frames (linear)", "#6a4ce2"), ("nnd", "Classical deconvolution", "#257de0"),
        ("cnn", "1D CNN deconvolution", "#00b894")]
INK, INK2 = "#191919", "#666666"


def load(run):
    p = res / f"{run}.json"
    if not p.exists():
        return None
    v = {}
    for r in json.load(open(p))["rows"]:
        if r["lags"] == 1:
            v[(r["features"], r["rate_hz"])] = r
    lp = res / f"{run}_lags.json"
    if lp.exists():
        for r in json.load(open(lp)):
            v[("dff_lag", r["rate_hz"])] = r
    return v


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(9.6, 8.0))
fig.subplots_adjust(top=0.86, hspace=0.42, wspace=0.22, left=0.08, right=0.98, bottom=0.1)
fig.suptitle("Calcium delays the steering signal more than it destroys it",
             x=0.01, y=0.985, ha="left", fontsize=11.5, fontweight="bold", color=INK)
values = {"r0": {}, "ladder_30hz": {}}

# Top: R0, grouped bars, one group per frame rate
r0 = load("r0")
w = 0.16
for j, (site, title) in enumerate(SITES):
    a = ax[0, j]
    for g, hz in enumerate((30, 10)):
        for i, (key, label, col) in enumerate(READ):
            row = r0.get((key, hz))
            if row is None:
                continue
            y = row[site]["r2"]
            values["r0"].setdefault(site, {}).setdefault(str(hz), {})[key] = y
            x = g + (i - 2) * (w + 0.02)
            a.bar(x, y, w, color=col, label=label if g == 0 else None, edgecolor="white", linewidth=1)
            a.annotate(f"{y:.2f}", (x, y), (0, 2), textcoords="offset points", ha="center", fontsize=7.2, color=INK)
    a.set_xticks([0, 1], ["30 Hz (33 ms frames)", "10 Hz (100 ms frames)"])
    a.set_ylim(0, 1.08); a.set_ylabel("Cross-validated R², roll rate")
    a.set_title(f"R0 real wiring: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)
h, l = ax[0, 0].get_legend_handles_labels()
fig.text(0.01, 0.945, "Deconvolution, or a linear decoder that also sees the next frames, gets back almost all of the R² that zero-lag dF/F decoding loses.", fontsize=9, color=INK2)
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=5, frameon=False, fontsize=8)

# Bottom: ladder at 30 Hz
have = [(lab, run, load(run)) for lab, run in LADDER]
have = [(lab, run, v) for lab, run, v in have if v is not None]
xs = list(range(len(have)))
for j, (site, title) in enumerate(SITES):
    a = ax[1, j]
    for key, label, col in READ:
        ys = [v.get((key, 30), {}).get(site, {}).get("r2") for _, _, v in have]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not pts:
            continue
        for (lab, _, _), y in zip(have, ys):
            if y is not None:
                values["ladder_30hz"].setdefault(site, {}).setdefault(lab, {})[key] = y
        style = "--" if key == "spikes" else "-"
        a.plot(*zip(*pts), style, marker="o", color=col, lw=2, ms=6, mec="white", mew=1.2, label=label)
    a.set_xticks(xs, [lab for lab, _, _ in have]); a.set_ylim(0, 1.05)
    a.set_xlabel("Wiring ladder (R0 real → R5 random); R1–R3 are draw 3")
    a.set_ylabel("Cross-validated R², roll rate, 30 Hz")
    a.set_title(f"Along the ladder: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)

fig.text(0.01, 0.01, "jGCaMP8m, saturating, N0 = 100 photons per neuron per 33 ms frame (Victor's primary rows, job 38889 "
         "movies regenerated exactly). Ridge regression, 5 folds over riders. CNN trained on R1–R3 draws 4 and 5 only, so every "
         "brain shown is held out.", fontsize=7.2, color=INK2, wrap=True)
for ext in ("png", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
json.dump(values, open(f"{out}.json", "w"), indent=1)
print(json.dumps(values, indent=1))
