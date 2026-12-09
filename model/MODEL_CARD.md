# Model card: vlfe_denoiser

Denoiser of shallow VLFE signals in ocean-bottom records of DONET (final model of the paper).

## Input and output

- Input: three components (up, north, east) of velocity, 2 Hz, band-passed 0.01–0.1 Hz
  (2nd-order Butterworth, zero phase), 400 s windows (800 samples, reflect-padded to 832
  inside the network), each normalized by the median absolute deviation of its three components.
- Output: signal (3 components) and noise (3 components), unconstrained ("free" output).
- For records longer than 400 s, windows are shifted by 75 s and overlap-added with a Hann taper.

## Network

1-D convolutional U-Net, 4.7 × 10⁶ parameters: six stride-2 convolution blocks (kernel 9,
batch normalization, GELU; 32, 64, 128, 256, 256, 256 channels), a bottleneck, six transposed
convolution blocks with skip connections, and a convolution head with six output channels.

## Training data

| Item | Content |
|---|---|
| Signal | 3-D finite-difference synthetic waveforms (OpenSWPC) for 100 sources on the plate boundary beneath DONET (perturbed location and mechanism), at the 22 DONET stations and 50 virtual stations. Sources split 70/15/15 and stations 51/10/11 into training/validation/test |
| Source time function | half Küpper, half Brownian slow earthquake (Ide, 2008); duration from log₁₀ T = 0.3404 Mw + 0.3824 (σ 0.156), 15–150 s |
| Amplitude | half with S/N uniform in −10 to 20 dB, half with Mw uniform in 3.0–4.5 (S/N kept in −20 to 30 dB); S/N = RMS ratio of the three components in 0.03–0.06 Hz |
| Noise | observed records of 12 DONET stations (KMB05–KMD16), 363 days of 2019, 223,687 windows of 400 s; split by day 254/54/55. Excluded: JMA earthquakes M ≥ 3.5 and teleseisms with their coda (extended by 2–6 h after large events), and slow earthquakes (tremor, VLFE) in the DONET area |
| Augmentation | arrival time −40 to 150 s, rotation of horizontals ±180°, polarity reversal (50%), noise-only windows (25%), two or three events in a window (10%) |

The synthetic waveforms and the list of noise windows (station, start time) are on Zenodo.
The noise waveforms themselves cannot be redistributed and are available from NIED.

## Loss and optimization

L = L_wave + 0.3 L_spec + L_cons + 0.1 L_SNR + 0.1 L_CC + 3 L_leak
(Huber loss on waveforms; L1 on STFT amplitude, weighted 1.1 in 0.03–0.06 Hz and 0.1 elsewhere;
consistency of signal + noise with the input; S/N and correlation terms; penalty on signal output
where there is no signal). AdamW (learning rate 3 × 10⁻⁴, cosine schedule, weight decay 10⁻⁵),
batch 32, 16,000 examples per epoch, 30 epochs; weights of the epoch with the lowest validation loss
(epoch 30).

## Performance

- Synthetic test set (4,000 examples): median correlation coefficient between denoised and true
  signal 0.86; median amplitude ratio 0.81; for noise-only windows the signal output is 0.009 times
  the noise RMS (median).
- Real data (0.03–0.06 Hz): see the paper.

## Limitations

- Intended for shallow VLFEs recorded by broadband ocean-bottom seismometers. Trained for DONET;
  it also worked without retraining at DONET stations off Cape Muroto (Figure S13 of the paper).
  Other networks and regions are largely untested.
- Not for deep VLFEs: with synthetic waveforms of deep sources at land stations (F-net), most of
  the signal was removed unless the S/N was high.
- Earthquakes were excluded from the training noise, so their long-period waves may pass to the
  signal output. Remove them with an earthquake catalog.
- Denoised amplitudes tend to be smaller than the true ones (median ratio 0.81 on synthetics).
