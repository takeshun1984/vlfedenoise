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

# rotation angle [deg]
ANGLE_DEG = {
    "KMA01": 39, "KMA02": 67, "KMA03": 226, "KMA04": 220,
    "KMB05": 155, "KMB06": 112, "KMB07": 65, "KMB08": 74,
    "KMC09": 155, "KMC10": 33, "KMC11": 279, "KMC12": 192,
    "KMD13": 63, "KMD14": 264, "KMD15": 267, "KMD16": 120,
    "KME17": 201, "KME18": 202, "KME19": 26, "KME20": 124,
}


def donet_angle(station):
    """Angle [deg] for a station code such as 'M.KMB05' or 'KMB05'."""
    code = station.split(".")[-1]
    if code not in ANGLE_DEG:
        raise KeyError(f"{station}: no orientation angle for --rotate-donet (only KMA01-KME20); rotate the horizontals beforehand")
    return ANGLE_DEG[code]


def rotate_donet(x_raw, y_raw, station):
    """Sensor-frame (X, Y) -> (east, north)."""
    th = np.radians(donet_angle(station))
    north = np.cos(th) * y_raw - np.sin(th) * x_raw
    east = np.sin(th) * y_raw + np.cos(th) * x_raw
    return east, north
