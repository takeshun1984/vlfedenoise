"""Signal processing used before denoising (identical to the training data)."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import iirfilter, resample_poly, sosfilt, zpk2sos


def _bandpass_sos(freqmin, freqmax, df, corners):
    fe = 0.5 * df
    z, p, k = iirfilter(corners, [freqmin / fe, freqmax / fe], btype="band",
                        ftype="butter", output="zpk")
    return zpk2sos(z, p, k)


def bandpass(data, freqmin, freqmax, df, corners=2, zerophase=True):
    """Butterworth band-pass along the last axis.

    Same result as ObsPy ``Trace.filter("bandpass", ..., zerophase=True)``
    (forward and backward ``sosfilt``), which was used for the training noise.
    """
    sos = _bandpass_sos(freqmin, freqmax, df, corners)
    out = sosfilt(sos, data, axis=-1)
    if zerophase:
        out = sosfilt(sos, out[..., ::-1], axis=-1)[..., ::-1]
    return np.ascontiguousarray(out)


def demean_detrend(data):
    """Remove the mean and a linear trend along the last axis."""
    data = np.asarray(data, dtype=np.float64)
    t = np.arange(data.shape[-1], dtype=np.float64)
    t -= t.mean()
    slope = (data * t).sum(axis=-1, keepdims=True) / (t * t).sum()
    return data - data.mean(axis=-1, keepdims=True) - slope * t


def resample(data, rate_in, rate_out):
    """Anti-aliased resampling (scipy ``resample_poly``) along the last axis."""
    if abs(rate_in / rate_out - 1) < 1e-6:
        return np.asarray(data, dtype=np.float64)
    fr = Fraction(rate_out / rate_in).limit_denominator(1000)
    if abs(float(fr) * rate_in / rate_out - 1) > 1e-6:
        raise ValueError(f"cannot resample {rate_in} Hz to {rate_out} Hz by a rational factor")
    return resample_poly(np.asarray(data, dtype=np.float64), fr.numerator, fr.denominator, axis=-1)
