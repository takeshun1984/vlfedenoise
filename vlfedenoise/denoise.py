"""Preprocessing and sliding-window denoising of 3-component records of any length."""
from __future__ import annotations

import numpy as np
import torch

from .filters import bandpass, demean_detrend, resample


def preprocess(x, rate_in, cfg):
    """(3, n) velocity record [U, N, E] -> (3, m) at 2 Hz, 0.01-0.1 Hz band-passed.

    Steps: mean removal, resampling to 2 Hz (if needed), mean and linear-trend removal,
    2nd-order zero-phase Butterworth band-pass. Same as for the training data.
    """
    p = cfg["preprocess"]
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] < 2:
        raise ValueError(f"record too short ({x.shape[-1]} samples)")
    if not np.isfinite(x).all():
        raise ValueError(f"record has {np.count_nonzero(~np.isfinite(x))} NaN or Inf samples")
    x = x - x.mean(axis=-1, keepdims=True)
    x = resample(x, rate_in, p["rate_hz"])
    x = demean_detrend(x)
    return bandpass(x, p["band_hz"][0], p["band_hz"][1], p["rate_hz"], p["corners"], p["zerophase"])


def mad_scale(x, eps=1e-12):
    """One scale for the three components of a window (median absolute deviation)."""
    s = float(np.median(np.abs(x - np.median(x))) * 1.4826)
    return s if np.isfinite(s) and s >= eps else eps


def sliding_denoise(x, model, device, n_win=800, hop=150, batch_size=32):
    """Denoise a preprocessed (3, N) record: split it into signal and noise, both (3, N).

    The record is cut into 400 s windows (800 samples) shifted by ``hop`` samples.
    Each window is normalized by its own MAD scale, denoised, scaled back, and the
    windows are overlap-added with a Hann taper. Absolute amplitude is preserved.
    """
    if not 1 <= hop <= n_win:
        raise ValueError(f"hop must be 1 to {n_win} samples (got {hop})")
    c, n = x.shape
    pad = 0
    if n < n_win:                       # short record: reflect-pad to one window
        pad = n_win - n
        x = np.pad(x, ((0, 0), (0, pad)), mode="reflect" if pad < n else "constant")
        n = x.shape[1]
    starts = list(range(0, max(n - n_win, 0) + 1, hop))
    if starts[-1] + n_win < n:
        starts.append(n - n_win)

    taper = np.hanning(n_win + 2)[1:-1]
    sig, noi, wsum = np.zeros((c, n)), np.zeros((c, n)), np.zeros(n)
    for b0 in range(0, len(starts), batch_size):
        chunk = starts[b0:b0 + batch_size]
        segs = [x[:, s0:s0 + n_win] for s0 in chunk]
        scales = [mad_scale(s) for s in segs]
        xt = torch.from_numpy(np.stack([s / sc for s, sc in zip(segs, scales)])).float().to(device)
        with torch.no_grad():
            sp, npd = model(xt)
        sp, npd = sp.cpu().numpy(), npd.cpu().numpy()
        for k, s0 in enumerate(chunk):
            sig[:, s0:s0 + n_win] += sp[k] * scales[k] * taper
            noi[:, s0:s0 + n_win] += npd[k] * scales[k] * taper
            wsum[s0:s0 + n_win] += taper
    good = wsum > 1e-12
    sig[:, good] /= wsum[good]
    noi[:, good] /= wsum[good]
    if pad:
        sig, noi = sig[:, :n - pad], noi[:, :n - pad]
    return sig, noi


def denoise_3c(x, rate_in, model, cfg, device, hop_sec=75.0, batch_size=32):
    """Raw (3, n) record [U, N, E] -> (input, signal, noise), each (3, m) at 2 Hz."""
    xp = preprocess(x, rate_in, cfg)
    rate = cfg["preprocess"]["rate_hz"]
    s, nz = sliding_denoise(xp, model, device, cfg["window"]["n_samples"],
                             int(round(hop_sec * rate)), batch_size)
    return xp, s, nz
