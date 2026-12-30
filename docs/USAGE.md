# Usage

## 1. Input data

Each station needs three SAC files of ground velocity: up, north and east.
The default file names are `<station>.Z.sac`, `<station>.Y.sac`, `<station>.X.sac`
(Z = up, Y = north, X = east), for example `M.KMB05.Z.sac`. Other names can be given with
`--pattern` and `--comps`, e.g. `--pattern "{station}.{comp}.SAC" --comps U,N,E`.

- **Units.** Any velocity unit. The denoiser normalizes each window, so the outputs are
  in the same unit as the input (we used nm/s).
- **Sampling rate.** Any rate that is a rational multiple of 2 Hz (e.g. 100, 25, 2 Hz).
  The records are resampled to 2 Hz. The three components must start at the same time
  (within 0.1 s). Stations that do not, or that have NaN or Inf samples, are skipped with a warning.
- **Orientation.** Horizontals must point north and east. DONET records distributed by
  NIED (https://www.mowlas.bosai.go.jp/) are in the sensor frame; add `--rotate-donet` to
  rotate them with the angles of Nakano et al. (2012) listed in `vlfedenoise/donet.py`
  (KMA01–KME20). The orientations may have changed since then at some stations, depending on
  the maintenance history (e.g. recovery and reinstallation of the sensors); check them for the
  period you analyze. Do not rotate records that are already rotated.
- **Instrument response.** Not removed (not needed in 0.01–0.1 Hz for DONET; for other
  instruments see Section 6).

The DONET waveforms cannot be redistributed. Please obtain them from NIED.

## 2. Event records

```bash
python scripts/denoise_event.py --in-dir <event dir> --out-dir <output dir> [options]
```

The event records of the paper are about 10 min long at 2 Hz. Records shorter than
400 s are reflect-padded to one window. Keep the event away from the ends of the record
(by a few hundred seconds), because the band-pass and the first and last windows have
edge effects.

## 3. Continuous records

```bash
python scripts/denoise_continuous.py <day dir> [<day dir> ...] --out-root <output root> \
    --rotate-donet --threads 8
```

Each input directory (e.g. a day of 25 Hz records) is denoised independently (consecutive
days are not joined) and written to `<output root>/<name of the input directory>/`. A 26 h, 25 Hz record of one station
takes a few seconds on 8 CPU threads. In the paper each day file started 1 h before midnight
(26 h records), so that the edges of consecutive days overlap.

Input directories with the same name (e.g. `2016/0410` and `2017/0410`) would share an output
directory and are refused; run them separately with different `--out-root`.

Data gaps: fill or cut them before denoising. A zero-filled gap or a step makes a
transient in 0.01–0.1 Hz, and the denoiser may pass part of it to the signal output
within a few hundred seconds of the gap. In the paper we excluded these intervals when
detecting VLFEs.

## 4. Options (both scripts)

| Option | Default | Meaning |
|---|---|---|
| `--model` | `model/vlfe_denoiser.pt` | weights |
| `--stations` | all found | stations to process |
| `--exclude` | `M.KMC21` | stations to skip |
| `--pattern` | `{station}.{comp}.sac` | file names in the input directory |
| `--comps` | `Z,Y,X` | codes for up, north, east |
| `--rotate-donet` | off | rotate DONET horizontals to north/east |
| `--hop-sec` | 75 | window shift [s], at most 400 (window length is fixed to 400 s) |
| `--no-input` | off | do not write `*.input.sac` |
| `--device` | `auto` | `cpu`, `cuda` or `mps` |
| `--threads` | PyTorch default | CPU threads |

## 5. Outputs

For every station and component (2 Hz, start time and header copied from the input; with
`--rotate-donet`, `CMPAZ` of the horizontals is set to 0 and 90):

| File | Content |
|---|---|
| `<station>.<comp>.signal.sac` | denoised VLFE signal (`KCMPNM` = e.g. `ZS`) |
| `<station>.<comp>.noise.sac` | estimated noise (`KCMPNM` = e.g. `ZN`) |
| `<station>.<comp>.input.sac` | preprocessed input (0.01–0.1 Hz) |

Signal plus noise is close to, but not exactly, the input (the network output is free and
the sum is only encouraged during training).

In the paper we analyzed the denoised signal in 0.03–0.06 Hz, after another band-pass;
the S/N weighting of the training was also defined in this band (see the model card).

## 6. Other networks

The denoiser does not use station names or locations, so records of any station can be
processed. It was, however, trained only with DONET noise (Kumano-nada, 12 stations, 2019)
and sources beneath DONET; other networks and regions are largely untested.

- **Target.** Shallow VLFEs recorded by broadband ocean-bottom seismometers. At DONET stations
  off Cape Muroto (not used in training) the denoiser worked without retraining (Figure S13 of
  the paper). It is not suitable for deep VLFEs: in our tests with synthetic waveforms of deep
  sources at land stations (F-net), most of the signal was removed unless the S/N was high.

- **File and station names.** There is no naming rule. The station name is the part of the
  file name that matches `{station}` in `--pattern`, and stations are found from the files
  of the up component. For example, `N.ABC01.BHZ.sac`, `N.ABC01.BHN.sac`, `N.ABC01.BHE.sac`
  are read with `--pattern "{station}.{comp}.sac" --comps BHZ,BHN,BHE` (station `N.ABC01`).
  Give `--comps` in the order up, north, east. Outputs keep these names.
- **Orientation.** Do not use `--rotate-donet` (it knows only KMA01–KME20 and skips other stations with
  "no orientation angle"). Rotate the horizontals to north and east beforehand. The horizontals
  were randomly rotated during training, so the denoiser itself should depend little on the
  orientation, but north and east are needed for source analyses.
- **Instrument.** A broadband sensor with low self-noise in 0.01–0.1 Hz is required. Correct
  the response to velocity in this band if it differs from a flat broadband response. With
  short-period (1 Hz) sensors, instrument self-noise in 0.03–0.06 Hz passed to the signal output.
- **Null test.** Process quiet records of the same stations (without VLFEs and earthquakes)
  and check the signal output. For DONET, the signal output of noise-only input was about
  −35 dB relative to the noise in 0.03–0.06 Hz (median; see the paper).
- **Earthquakes.** Long-period waves of regular earthquakes may pass to the signal output;
  remove them with an earthquake catalog.

## 7. Checking the results

The denoiser can pass part of earthquake waves and of instrument transients to the
signal output. Before interpreting a signal, compare with a null test: records of the
same stations at times without VLFEs, processed in the same way.

## References

- Nakano, M., Tonegawa, T., & Kaneda, Y. (2012). Orientations of DONET seismometers estimated from seismic waveforms. JAMSTEC Report of Research and Development, 15, 77–89. https://doi.org/10.5918/jamstecr.15.77
