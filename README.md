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

## Follow-up: can deconvolution recover the lost signal?

![Roll-rate R² after spike recovery from dF/F, R0 and along the wiring ladder](figures/deconv_r2_ladder.png)

**Finding: calcium mostly delays the steering signal rather than destroying it.** The dF/F decoder above uses only the current frame, while the indicator's response peaks a frame or more after the spikes. Recovering spike estimates from dF/F, then running the same ridge decoder, brings R² back to the level of true spikes on the real and lightly perturbed brains:

| Real wiring (R0), 30 Hz | Spikes | Raw dF/F | dF/F + next 3 frames (linear) | Classical deconvolution | 1D CNN |
|---|---:|---:|---:|---:|---:|
| Descending neurons (1,314) | 0.91 | 0.55 | 0.90 | 0.92 | 0.94 |
| Wing-motor neurons (67) | 0.69 | 0.22 | 0.62 | 0.60 | 0.70 |

At 10 Hz the CNN reaches 0.96 (descending) and 0.80 (wing motor), against 0.97 and 0.83 from spikes. R1 to R3 show the same pattern. On the most scrambled brains (R3.5 to R5), raw dF/F is already close to spikes, and every calcium readout matches or beats zero-lag spikes, which suggests slower dynamics that a slow indicator integrates.

- **Classical:** nonnegative deconvolution with the known frame-averaged jGCaMP8m kernel and the same Hill saturation used to make the movies. It optimizes the OASIS/FOOPSI objective with an L1 penalty, solved by projected Adam in PyTorch.
- **Learned:** a ~26k-parameter dilated, non-causal 1D CNN trained with a Poisson loss on (dF/F, spike count) pairs from six brains (R1 to R3, draws 4 and 5). Every brain in the figure is held out from training.

**Caveat: lookahead.** A plain linear decoder that is also given the next three dF/F frames already recovers most of the R² (R0 descending: 0.90). Deconvolution adds only a little on top, mainly at the wing-motor site. All three methods use frames after the target frame, so these numbers describe offline analysis, not a causal real-time readout.

The full methods are in [`deconvolution/METHODS.md`](deconvolution/METHODS.md). Running the code needs a [fly-brain](https://github.com/victory-c/fly-brain) checkout. The roll-rate traces are not in that repository, so `replay_all.sh` re-runs each brain's replay on CPU (about 25 minutes per brain on 4 cores). The regenerated spike counts matched the committed ones exactly for all seven brains.

```bash
export FLY_BRAIN=~/fly-brain DECONV_WORK=~/deconv-work   # fly-brain checkout with the prebuilt brain; scratch folder
bash deconvolution/code/replay_all.sh r0                 # roll-rate trace for one brain
python deconvolution/code/recover.py r0 nnd cnn          # recovered spikes (uses the weights in deconvolution/weights/)
python deconvolution/code/evaluate.py r0 --no-lags && python deconvolution/code/lagctl.py r0
python deconvolution/code/plot_deconv.py deconvolution/results figures/deconv_r2_ladder   # redraws from the committed results
```

## Follow-up 2: decoding in real time

![Causal decoders vs spikes and the offline CNN, latency cost, and the wiring ladder](figures/causal_decoding.png)

**Finding: a live calcium readout keeps most of the steering signal if it has a memory.** All of the decoders above use frames recorded after the one being decoded. A decoder steering the bike live can only use the current and earlier frames. On the real and lightly perturbed brains (R0 to R3, 30 Hz), a small GRU that sees only past dF/F frames reaches R² 0.82–0.91 at the descending site and 0.83–0.90 at the wing-motor site. The same GRU run on true spike counts reaches 0.94–0.97, so calcium costs a live decoder 0.06–0.12.

| R0, 30 Hz, causal unless marked | Descending | Wing motor |
|---|---:|---:|
| Spikes, GRU (causal ceiling) | 0.97 | 0.97 |
| dF/F, current frame (ridge) | 0.55 | 0.22 |
| dF/F, past 133 ms (ridge) | 0.88 | 0.58 |
| dF/F, Kalman filter | 0.83 | 0.55 |
| dF/F, causal CNN deconvolution | 0.87 | 0.48 |
| dF/F, GRU | 0.91 | 0.90 |
| dF/F, offline CNN (not causal) | 0.94 | 0.70 |

Waiting for later frames buys little. Letting the windowed ridge see 100 ms past the target frame adds only 0.02–0.07 R² at the descending site on R0 to R3. The large gain comes from memory, not lookahead: the GRU beats every short-window decoder, and at the wing-motor site it beats even the offline CNN. Part of that advantage is the bike's own dynamics, since remembering recent roll rate helps predict the current one. That is why the spike GRU, not current-frame spikes, is the reference. The methods, all numbers and caveats are in [`deconvolution/CAUSAL.md`](deconvolution/CAUSAL.md).

```bash
python deconvolution/code/train.py 30 4000 2 causal      # causal CNN (weights in deconvolution/weights/cnn_causal_*.pt)
python deconvolution/code/causal.py r0                   # every causal row for one brain (needs the replay and recovered spikes)
python deconvolution/code/plot_causal.py deconvolution/results figures/causal_decoding
```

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
| `deconvolution/code/` | Spike recovery (classical and CNN), decoding, lagged-dF/F control, causal decoders (ridge, Kalman, GRU, causal CNN), CNN training and plotting |
| `deconvolution/weights/` | Trained CNN weights (offline and causal) for 30 Hz and 10 Hz |
| `deconvolution/results/` | Per-brain decoding results for the seven ladder brains |
| `deconvolution/METHODS.md` | Methods for the deconvolution follow-up |
| `deconvolution/CAUSAL.md` | Methods and results for real-time (causal) decoding |
| `figures/causal_decoding.*` | Causal-decoding figure and its plotted values |
| `figures/deconv_r2_ladder.*` | Deconvolution figure and its plotted values |

## Credits

The brain model, bike simulation, calcium pipeline (`tools/track_c_calcium.py`) and the decoding results in `data/` come from [fly-brain](https://github.com/victory-c/fly-brain) by Victor Chun (MIT License, copy in `data/track_c_confirmatory/LICENSE-fly-brain`); see that repository's `CITATION.cff` for the connectome and model it builds on. The deconvolution code imports the movie and decoder functions from `tools/track_c_calcium.py` and `tools/track_c.py` unchanged and replays Victor's trained decoders. This repository adds the figures, their plotting code, the web version, the spike-recovery follow-up, and the methods write-ups, by Juyeon ([@juye0nn](https://github.com/juye0nn)).

Indicator parameters: Zhang, Y. et al. Fast and sensitive GCaMP calcium indicators for imaging neural populations. *Nature* 615, 884–891 (2023).
