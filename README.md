# What would a microscope see? Decoding bike steering from simulated calcium imaging

![Roll-rate decoding R², spike counts vs simulated jGCaMP8m dF/F](figures/gcamp_r2_vs_framerate.png)

**Finding: calcium blur, not frame rate, limits how well a microscope could read steering.** In a whole-brain spiking model of the fruit fly that learns to ride a bike, a linear decoder reads the bike's roll rate almost perfectly from spike counts. Simulated jGCaMP8m imaging of the same neurons keeps about half of that signal at the descending neurons and about a third at the wing-motor neurons. Going from 30 Hz to 10 Hz frames barely matters, because the indicator's ~300 ms calcium decay already blurs anything faster.

| Real wiring (R0) | Spikes, 10 Hz | dF/F, 10 Hz | Spikes, 30 Hz | dF/F, 30 Hz |
|---|---:|---:|---:|---:|
| Descending neurons (1,314) | 0.97 | 0.50 | 0.91 | 0.55 |
| Wing-motor neurons (67) | 0.83 | 0.24 | 0.69 | 0.22 |

Values are cross-validated R² for roll rate. The bottom row of the figure repeats the 30 Hz comparison along a "wiring ladder" from the real connectome (R0) through increasingly scrambled brains to random wiring (R5). The gap between spikes and calcium closes only on the most scrambled brains, whose spike decoders are weaker to begin with.

## Context

This is the imaging-and-readout panel ("Track C") of [fly-brain](https://github.com/victory-c/fly-brain) by Victor Chun, which runs the whole male *Drosophila* CNS (166,700 neurons) as a spiking network in PyTorch and trains it to ride a road bike. The panel asks a practical question for anyone planning to record from a real fly: how much of the steering signal would a calcium indicator and a camera actually keep?

## Methods

Each brain's trained 4.5 m/s steering decoder was replayed for 48 riders over 15 s, recording spike counts in 10 ms bins at two readout sites: all 1,314 descending neurons and the 67 wing-motor neurons. Spikes were placed at bin centres on a 1 ms grid and convolved with a double-exponential calcium kernel, then passed through a Hill nonlinearity, dF/F = Dmax·xⁿ/(xⁿ + Kⁿ). Kernel time constants and Dmax were fitted so that one spike reproduces the published jGCaMP8m half-rise (7.4 ms) and half-decay (134 ms), and 10 and 160 spikes at 83 Hz reproduce the published peaks (Zhang et al. 2023, *Nature* 615:884, Extended Data Table 3). n = 1.92 is the purified-protein Hill coefficient, and K gives the published 1-AP dF/F of 0.75.

Frames were the mean dF/F over each frame period at 30 Hz (33.3 ms) or 10 Hz (100 ms), with Poisson photon noise at 100 photons per neuron per 33.3 ms frame (30 and 300 as sensitivity checks, shaded in the figure). The first 1 s of each rider and every frame after a fall were dropped. The target was the bike's mean roll rate over each frame. Ridge regression mapped the current frame of all site neurons to roll rate, with 5-fold cross-validation over riders (a test rider never contributes training frames) and the penalty chosen once per site from 10⁻¹ to 10⁶. The baseline is the same decoder on spike counts summed over the same frames.

**Caveat.** Culture kinetics at room temperature stand in for fly neurons in vivo, so these numbers describe what this indicator model does to the simulator's spikes, not what a fly imaging experiment would record.

## Reproduce the figure

```bash
pip install -r requirements.txt
python plot_gcamp_r2.py          # writes figures/gcamp_r2_vs_framerate.{png,svg,json}
```

The JSON lists every plotted value. `web/index.html` is a standalone interactive version of the figure with the methods; open it in a browser.

## Repository

| Path | What it is |
|---|---|
| `plot_gcamp_r2.py` | Draws the figure from the results in `data/` |
| `figures/` | The figure (PNG, SVG) and its plotted values (JSON) |
| `web/index.html` | Interactive web version |
| `data/track_c_confirmatory/` | Per-brain calcium decoding results from fly-brain (13 brains, R0 to R5) |

## Credits

The brain model, bike simulation, calcium pipeline (`tools/track_c_calcium.py`) and the decoding results in `data/` come from [fly-brain](https://github.com/victory-c/fly-brain) by Victor Chun (MIT License, copy in `data/track_c_confirmatory/LICENSE-fly-brain`); see that repository's `CITATION.cff` for the connectome and model it builds on. This repository adds the figure, its plotting code, the web version, and the methods write-up, by Juyeon ([@juye0nn](https://github.com/juye0nn)).

Indicator parameters: Zhang, Y. et al. Fast and sensitive GCaMP calcium indicators for imaging neural populations. *Nature* 615, 884–891 (2023).
