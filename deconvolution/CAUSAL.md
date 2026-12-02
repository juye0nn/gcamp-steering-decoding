# Real-time (causal) decoding from simulated jGCaMP8m dF/F: methods

**Question.** The decoders in [METHODS.md](METHODS.md) all use frames recorded after the frame being decoded. A microscope steering the bike live cannot do that. How much roll-rate information is left when a decoder sees only the current and earlier frames, and what does waiting for later frames buy?

**Data and scoring.** The dF/F movies, roll-rate targets, riders and folds are the same as in METHODS.md (jGCaMP8m with saturation, N0 = 100, 30 Hz and 10 Hz, the seven ladder brains R0 to R5). Every decoder predicts the mean roll rate of frame k. Within each frame rate, all decoders are scored on the same samples. A sample is a frame after the 1 s burn-in with at least three earlier frames at 30 Hz (one at 10 Hz) and 100 ms of later frames, during which the rider was still up. R² is pooled out of fold over 5 folds of riders.

**Causal decoders** (frame k sees frames ≤ k only):
- **Ridge on a past window:** the same ridge as before, on dF/F frames k−3 … k at 30 Hz (k−1 … k at 10 Hz), about 133 ms and 200 ms of history.
- **Causal inverse filter:** online deconvolution that inverts the Hill curve and subtracts the calcium carried over from frame k−1 (e_k = max(0, x_k − r·x_{k−1}), with r the kernel's decay per frame), followed by zero-lag ridge.
- **Causal CNN deconvolution:** the CNN of METHODS.md rebuilt with left-only padding, and per-time-step LayerNorm instead of GroupNorm, because GroupNorm pools over time. It was retrained on the same six brains (R1 to R3, draws 4 and 5) and followed by zero-lag ridge. A test confirms that its output at frame t does not change when frames after t change.
- **Kalman filter:** the state is the roll rate over the last 6 frames at 30 Hz (2 at 10 Hz), long enough to hold the calcium delay, with AR dynamics. The observation is the top 64 (descending) or 20 (wing-motor) principal components of the site's dF/F. All matrices are fitted by least squares on the training riders, including the PCA. The filter runs forward only.
- **GRU:** a one-layer GRU (64 units) on the same principal components, trained full-batch with Adam on the training riders. The epoch is chosen on an inner split of the training riders (every fifth one), so test riders choose nothing.

**References.** Spike counts in the current frame, spike counts over the same past window, and the same GRU on spike counts. The spike GRU is the fair ceiling for a decoder with a long memory. The non-causal offline CNN from METHODS.md is included for comparison.

**Latency cost.** Ridge on a 4-frame (30 Hz) or 2-frame (10 Hz) dF/F window, slid so that it ends 0, 33, 67 or 100 ms after the target frame (0 or 100 ms at 10 Hz). Zero lookahead is causal.

**Results (30 Hz unless stated).**
- A live readout keeps most of the signal if it has a memory. On R0 to R3, the dF/F GRU reaches R² 0.82–0.91 at the descending site and 0.83–0.90 at the wing-motor site. The same GRU on spikes reaches 0.94–0.97 at both sites, so the cost of calcium for a live decoder is 0.06–0.12. On R0 the GRU (0.91 descending, 0.90 wing motor) beats the offline CNN followed by zero-lag ridge (0.94, 0.70) at the wing-motor site.
- Short-memory causal decoders do worse. Ridge on the past 133 ms gives 0.77–0.88 (descending) and 0.51–0.64 (wing motor). The Kalman filter gives 0.71–0.83 and the causal CNN 0.77–0.87 (descending). The causal inverse filter is barely better than raw dF/F (0.47–0.58 against 0.36–0.55), because a spike's fluorescence mostly lands in the next frame.
- Waiting buys little. Letting the window ridge see 100 ms past the target frame raises descending R² by 0.02–0.07 and wing-motor R² by 0.04–0.06 at 30 Hz (R0: 0.88 → 0.90 and 0.58 → 0.62). At 10 Hz, waiting one frame gains 0.03–0.08 (descending) and 0.00–0.03 (wing motor).
- On the scrambled brains (R3.5 to R5) the GRU still leads the causal decoders, but its gap to the spike GRU stays 0.06–0.18.

**Caveats.** The GRU and Kalman filter use principal components fitted on the training riders, and their hyperparameters (64 units, 64 or 20 components, learning rate) were set once and not tuned. Any tuning was done on training riders only. A GRU's advantage partly reflects the bike's own dynamics: a decoder that remembers the recent roll rate can predict the current one. That is legitimate for a live readout, but it is why the spike GRU, not zero-lag spikes, is the right ceiling. The indicator model caveats from METHODS.md apply here too.

Code: `deconvolution/code/causal.py` (all rows for one brain), `train.py ... causal` (causal CNN), `plot_causal.py` (figure). Results: `deconvolution/results/<brain>_causal.json`.
