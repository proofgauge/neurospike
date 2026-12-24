# neurospike

**Spiking neural network (Izhikevich + STDP) and multi-electrode cortical array / BCI decoder simulator.**
Pure Python + NumPy, CPU-only, MIT licensed.

![neurospike demo](docs/demo.gif)

## What it simulates

- **Biophysical spiking core**: 1,600 Izhikevich cortical neurons on a 40x40 sheet (80% excitatory regular-spiking, 20% inhibitory fast-spiking), distance-dependent sparse connectivity with axonal delays, conductance-based AMPA/GABA synapses, Poisson background bombardment, and pair-based trace **STDP** on excitatory synapses.
- **Multi-electrode cortical probe**: a virtual 64-channel (8x8) array reads multi-unit threshold crossings per channel, the population firing rate (Hz), a synaptic-current **LFP** proxy, spectral band power (theta / beta / gamma / ripple) and a Golomb-Rinzel synchrony index.
- **BCI decoder**: a 2D population-vector decoder turns direction-tuned population activity into an intended cursor / reach trajectory and reports decode MSE and correlation against the target path.

## Presets

| Preset | What it shows |
| --- | --- |
| `motor-cortex` | Primary motor cortex directional tuning with topographic direction map; center-out reach trajectories decoded by population vector |
| `bci-cursor-decode` | Closed-loop implant decoding of an intended figure-eight cursor path with real-time MSE |
| `stdp-associative` | Causal A-then-B pairing potentiates the A->B synaptic bundle (weight curve inset) |
| `gamma-oscillation` | Excitatory-inhibitory PING loop synchronised near 40 Hz |
| `hippocampal-replay` | Sharp-wave ripple events sweeping sequentially across the sheet |
| `visual-v1` | Oriented drifting bar driving a retinotopic V1 traveling activation band |

![proof sheet](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/neurospike
```

## CLI

```bash
neurospike list                                   # list presets
neurospike render --preset gamma-oscillation --out gamma.png
neurospike render --preset stdp-associative --out stdp.png --json spikes.json
neurospike analyze --preset bci-cursor-decode     # JSON telemetry
neurospike sheet --out docs/proof-sheet.png        # 3x2 comparison sheet
neurospike demo --out docs/demo.gif                # 480x270 animated showcase
neurospike studio --port 8765                      # local dark-mode web UI
```

Overrides for `render` / `analyze`: `--ei-balance`, `--drive`, `--stdp-lr`, `--noise`, `--seed`, `--phase`.

## Studio

`neurospike studio` serves a dark electrophysiology console on `http://127.0.0.1:8765` with a preset selector, sliders for **E/I Balance**, **External Drive**, **STDP Learning Rate** and **Noise**, a time-phase scrubber with playback, live telemetry cards, and one-click **PNG** and **JSON spike-train** export.

## Python API

```python
from neurospike import simulate, telemetry

res = simulate("bci-cursor-decode")
print(telemetry(res))
print(res.spikes.shape, res.decode_mse)
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## License

MIT
