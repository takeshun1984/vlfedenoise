"""Horizontal-component orientation of the DONET stations (Kumano-nada network, KMA01-KME20).

DONET records are distributed with horizontal components in the sensor frame.
``rotate_donet`` rotates them to geographic north (Y) and east (X) with the angles
used in this study (the same as for the training noise). Records that are already
rotated (e.g. our 2 Hz event records) must not be rotated again.
The angles follow Nakano et al. (2012):
Nakano, M., Tonegawa, T., & Kaneda, Y. (2012). Orientations of DONET seismometers estimated from seismic waveforms. JAMSTEC Report of Research and Development, 15, 77–89. https://doi.org/10.5918/jamstecr.15.77
M.KMC21 is not listed because its orientation is not corrected; we do not use it.
"""
from __future__ import annotations

import numpy as np

# rotation angle [deg] for KMA01, KMA02, ..., KME20 (index = last two digits - 1)
ANGLE_DEG = [39, 67, 226, 220, 155, 112, 65, 74, 155, 33,
             279, 192, 63, 264, 267, 120, 201, 202, 26, 124]


def donet_angle(station):
    """Angle [deg] for a station code such as 'M.KMB05' or 'KMB05'."""
    code = station.split(".")[-1]
    if not (code.startswith("KM") and code[2] in "ABCDE" and code[3:].isdigit()):
        raise KeyError(f"{station}: no orientation angle for --rotate-donet (only KMA01-KME20); rotate the horizontals beforehand")
    k = int(code[3:])
    if not 1 <= k <= 20:
        raise KeyError(f"{station}: no orientation angle for --rotate-donet (only KMA01-KME20); rotate the horizontals beforehand")
    return ANGLE_DEG[k - 1]


def rotate_donet(x_raw, y_raw, station):
    """Sensor-frame (X, Y) -> (east, north)."""
    th = np.radians(donet_angle(station))
    north = np.cos(th) * y_raw - np.sin(th) * x_raw
    east = np.sin(th) * y_raw + np.cos(th) * x_raw
    return east, north
