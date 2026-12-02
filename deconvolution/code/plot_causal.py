#!/usr/bin/env python3
"""Real-time (causal) decoding of roll rate from simulated jGCaMP8m dF/F: figure from results/<run>_causal.json.

  row 1: R0 at 30 Hz, every decoder, descending (DN) and wing-motor (WM) sites
  row 2: R0 latency cost: ridge on a dF/F window allowed to see 0-100 ms past the target frame, 30 and 10 Hz
  row 3: the wiring ladder at 30 Hz: best causal decoder vs offline CNN, spikes and raw dF/F
Usage: python plot_causal.py RESULTS_DIR OUT_PREFIX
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
INK, INK2 = "#191919", "#666666"
# key -> (label, colour, causal?)
DEC = [("spikes", "Spikes, current frame (ridge)", "#9a9a9a", True),
       ("spikes_window", "Spikes, past 133 ms (ridge)", "#5c5c5c", True),
       ("spikes_gru", "Spikes, GRU", INK, True),
       ("dff", "dF/F, current frame (ridge)", "#f47230", True),
       ("dff_window0", "dF/F, past 133 ms (ridge)", "#6a4ce2", True),
       ("dff_kalman", "dF/F, Kalman filter", "#f2a600", True),
       ("dff_gru", "dF/F, GRU", "#ec4647", True),
       ("cnn_causal", "dF/F, causal CNN deconvolution", "#00b894", True),
       ("cnn_offline", "dF/F, offline CNN (sees future)", "#257de0", False)]


def load(run):
    p = res / f"{run}_causal.json"
    if not p.exists():
        return None
    v = {}
    for r in json.load(open(p))["rows"]:
        f = r["features"]
        if f == "dff_window":
            key = f"dff_window{r['lookahead_frames']}"
        elif f == "spikes_window":
            key = "spikes_window" 
        else:
            key = f
        v[(key, r["rate_hz"])] = r
    return v


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(3, 2, figsize=(10, 11.2))
fig.subplots_adjust(top=0.87, hspace=0.5, wspace=0.22, left=0.08, right=0.98, bottom=0.085)
fig.suptitle("A live calcium readout keeps most of the steering signal if it has a memory", x=0.01, y=0.99, ha="left",
             fontsize=12, fontweight="bold", color=INK)
fig.text(0.01, 0.962, "On R0 to R3 at 30 Hz, a GRU that sees only past dF/F frames reaches R² 0.82–0.91 (descending) and 0.83–0.90 (wing motor), "
         "0.06–0.12 below the same GRU on spikes.", fontsize=9, color=INK2)
values = {"r0_30hz": {}, "latency_r0": {}, "ladder_30hz": {}}
r0 = load("r0")

# Row 1: R0 bars
for j, (site, title) in enumerate(SITES):
    a = ax[0, j]
    for i, (key, label, col, causal) in enumerate(DEC):
        row = r0.get((key, 30))
        if row is None:
            continue
        y = row[site]["r2"]
        values["r0_30hz"].setdefault(site, {})[key] = y
        a.bar(i, y, 0.78, color=col, label=label, edgecolor="white", linewidth=1,
              hatch=None if causal else "///")
        a.annotate(f"{y:.2f}", (i, max(y, 0)), (0, 2), textcoords="offset points", ha="center", fontsize=7.4, color=INK)
    a.axvline(len(DEC) - 1.5, color="#bbbbbb", lw=0.8, ls=":")
    a.set_xticks([])
    a.set_ylim(0, 1.08); a.set_ylabel("Cross-validated R², roll rate")
    a.set_title(f"R0 real wiring, 30 Hz: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=3, frameon=False, fontsize=8)

# Row 2: latency cost on R0
for j, (site, title) in enumerate(SITES):
    a = ax[1, j]
    for hz, col, mk in ((30, "#6a4ce2", "o"), (10, "#00b894", "s")):
        pts = sorted((r["lookahead_ms"], r[site]["r2"]) for (k, f), r in r0.items() if k.startswith("dff_window") and f == hz)
        values["latency_r0"].setdefault(site, {})[str(hz)] = pts
        a.plot(*zip(*pts), "-", marker=mk, color=col, lw=2, ms=7, mec="white", mew=1.2, label=f"Ridge on dF/F window, {hz} Hz")
        for x, y in pts:
            a.annotate(f"{y:.2f}", (x, y), (9, -3) if hz == 10 else (0, 7), textcoords="offset points",
                       ha="left" if hz == 10 else "center", fontsize=7.4, color=INK)
    sp = r0[("spikes_window", 30)][site]["r2"]
    a.axhline(sp, color=INK, ls="--", lw=1.2); a.annotate("spikes, past 133 ms, 30 Hz", (100, sp), (0, 4), textcoords="offset points",
                                                     ha="right", fontsize=7.4, color=INK2)
    a.set_xticks([0, 33.3, 66.7, 100], ["0\n(causal)", "33", "67", "100"]); a.set_xlim(-8, 118)
    a.set_xlabel("Lookahead allowed past the target frame (ms)"); a.set_ylabel("Cross-validated R²")
    lo = min(y for v in values["latency_r0"][site].values() for _, y in v)
    a.set_ylim(max(0, lo - 0.15), 1.02)
    a.set_title(f"R0: what waiting for later frames buys, {title.split(' (')[0].lower()}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=7.6, loc="lower right")

# Row 3: ladder at 30 Hz
have = [(lab, load(run)) for lab, run in LADDER]
have = [(lab, v) for lab, v in have if v is not None]
xs = list(range(len(have)))
for j, (site, title) in enumerate(SITES):
    a = ax[2, j]
    for key, label, col, causal in DEC:
        if key not in ("spikes_gru", "dff", "dff_gru", "dff_window0", "cnn_offline"):
            continue
        ys = [v.get((key, 30), {}).get(site, {}).get("r2") for _, v in have]
        for (lab, _), y in zip(have, ys):
            if y is not None:
                values["ladder_30hz"].setdefault(site, {}).setdefault(lab, {})[key] = y
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        a.plot(*zip(*pts), "--" if key in ("spikes_gru", "cnn_offline") else "-", marker="o", color=col, lw=2, ms=6,
               mec="white", mew=1.2)
    a.set_xticks(xs, [lab for lab, _ in have]); a.set_ylim(0, 1.05)
    a.set_xlabel("Wiring ladder (R0 real → R5 random); R1–R3 are draw 3")
    a.set_ylabel("Cross-validated R², 30 Hz")
    a.set_title(f"Along the ladder: {title}", loc="left", fontsize=9.5, color=INK)
    a.grid(axis="y", color="#e5e5e5", lw=0.8); a.set_axisbelow(True)

fig.text(0.01, 0.005, "jGCaMP8m, saturating, N0 = 100. Ridge rows: 5 folds over riders, penalty by inner split. Kalman and GRU "
         "use 64 (DN) or 20 (WM) PCs fitted on training riders; the GRU's epoch is picked on held-out training riders. "
         "CNNs trained on R1–R3 draws 4–5 only. Hatched = not causal.", fontsize=7.2, color=INK2, wrap=True)
for ext in ("png", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
json.dump(values, open(f"{out}.json", "w"), indent=1)
print(json.dumps(values, indent=1))
