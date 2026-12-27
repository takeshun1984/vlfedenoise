# vlfedenoise — deep-learning denoising of shallow VLFE signals in ocean-bottom records

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263175.svg)](https://doi.org/10.5281/zenodo.25263175)

A deep-learning denoiser that splits three-component ocean-bottom velocity records
into a **very-low-frequency earthquake (VLFE) signal** and **noise** in the 0.01–0.1 Hz
band. It was trained for the DONET network off the Kii Peninsula (Nankai Trough),
Japan, and is the denoiser used in

> Takemura, S., & Okada, Y. Shallow very low frequency earthquake analysis based on deep-learning denoising. Submitted to Journal of Geophysical Research: Solid Earth.

This repository contains only the trained denoiser and the scripts to apply it.
The training data (synthetic waveforms and the list of noise windows), the VLFE catalogs,
the moment rate functions and the figures of the paper are on Zenodo: https://doi.org/10.5281/zenodo.24966352.

## Contents

| Path | What it is |
|---|---|
| `model/vlfe_denoiser.pt` | trained weights (final model of the paper), SHA-256 in `.sha256` |
| `model/MODEL_CARD.md` | training data, losses, performance and limitations |
| `vlfedenoise/` | preprocessing, network, sliding-window denoising, SAC I/O |
| `scripts/denoise_event.py` | denoising of event records (one directory of SAC files) |
| `scripts/denoise_continuous.py` | denoising of continuous records (e.g. one directory per day) |
| `docs/USAGE.md` | how to prepare the input and run both scripts |

## Installation

Python ≥ 3.9 with NumPy, SciPy and PyTorch (CPU is enough; a GPU is used if available).

```bash
git clone https://github.com/takeshun1984/vlfedenoise.git && cd vlfedenoise
pip install -r requirements.txt
(cd model && sha256sum -c vlfe_denoiser.pt.sha256)
```

## Quick start

```bash
# event records: <in-dir>/<station>.{Z,Y,X}.sac (up, north, east), any length
python scripts/denoise_event.py --in-dir data/202012120943 --out-dir out/202012120943

# continuous records from NIED (horizontals in the sensor frame), one directory per day
python scripts/denoise_continuous.py data/20160410 data/20160411 \
    --out-root out/continuous --rotate-donet --threads 8
```

For every station and component the output directory contains
`<station>.<comp>.signal.sac`, `.noise.sac` and `.input.sac` (2 Hz, 0.01–0.1 Hz,
same units and start time as the input). See `docs/USAGE.md`.

From Python:

```python
from vlfedenoise import load_model, denoise_3c
model, cfg, device = load_model("model/vlfe_denoiser.pt")
inp, signal, noise = denoise_3c(x, rate_hz, model, cfg, device)   # x: (3, n) up, north, east
```

## What the denoiser does

1. Remove the mean, resample to 2 Hz, remove mean and linear trend, and band-pass
   0.01–0.1 Hz (2nd-order Butterworth, zero phase).
2. Cut the record into 400 s windows (800 samples) shifted by 75 s, and normalize each
   window by the median absolute deviation of its three components.
3. Apply the network (1-D convolutional U-Net, 4.7 M parameters), which returns signal and
   noise for each window; multiply back the normalization, so absolute amplitudes are kept.
4. Overlap-add the windows with a Hann taper.

## Notes and limitations

- Intended for **shallow VLFEs recorded by broadband ocean-bottom seismometers**. It was
  trained with DONET noise (12 stations, 2019) and 3-D synthetic waveforms for sources
  on the shallow plate boundary beneath DONET. Without retraining, it also retained shallow
  VLFE signals at DONET stations off Cape Muroto, which were not used in training
  (Figure S13 of the paper).
- **Deep VLFEs are outside its scope.** In our tests with synthetic waveforms of deep
  sources at land stations (F-net), the denoiser removed most of the signal unless the
  S/N was high. Use a denoiser trained with waveforms of the target sources instead.
- For other networks or regions, check against a null test (records without VLFEs).
  See `docs/USAGE.md`, Section 6, for file names, orientation and instruments.
- Regular earthquakes are not in the training noise. Their long-period waves may pass
  to the signal output; remove them afterwards with an earthquake catalog.
- The horizontal components must be oriented to north and east. M.KMC21 is skipped
  by default because its orientation is not corrected.
- The DONET sensor orientations used by `--rotate-donet` follow Nakano et al. (2012). They may
  have changed since then at some stations, depending on the maintenance history (e.g. recovery
  and reinstallation of the sensors). Check the orientations for the period you analyze.
- Instrument response is not removed (the DONET broadband sensors are flat in this band).
- The code and documentation in this repository were developed with the assistance of
  Claude (Anthropic), an AI assistant. The authors reviewed and tested the code and are
  responsible for its content.

## License

MIT License (see `LICENSE`). The trained weights in `model/` are released under the same license.

## Citation

If you use this denoiser, please cite the paper above and the software:

> Takemura, S. (2026). vlfedenoise: deep-learning denoiser of shallow very low frequency earthquake signals in ocean-bottom seismograms [Software]. Zenodo. https://doi.org/10.5281/zenodo.25263175

This DOI always resolves to the latest version; the DOI of each version is listed on the Zenodo page.
