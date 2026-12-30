"""Minimal SAC binary reader/writer (no ObsPy dependency).

Byte order is detected from NVHDR. The writer copies the header of a template trace
(station, start time, ...) and updates DELTA, NPTS, DEPMIN/DEPMAX/DEPMEN and E.
"""
from __future__ import annotations

import numpy as np

HDR_BYTES = 632
FUNDEF = -12345.0
IUNDEF = -12345

# float header words
F_DELTA, F_DEPMIN, F_DEPMAX = 0, 1, 2
F_B, F_E, F_O = 5, 6, 7
F_STLA, F_STLO, F_STEL, F_STDP = 31, 32, 33, 34
F_EVLA, F_EVLO, F_EVEL, F_EVDP, F_MAG = 35, 36, 37, 38, 39
F_USER0 = 40
F_DIST, F_AZ, F_BAZ, F_GCARC = 50, 51, 52, 53
F_DEPMEN, F_CMPAZ, F_CMPINC = 56, 57, 58

# int header words (index = word - 70)
I_NZYEAR, I_NZJDAY, I_NZHOUR, I_NZMIN, I_NZSEC, I_NZMSEC = 0, 1, 2, 3, 4, 5
I_NVHDR, I_NPTS, I_IFTYPE, I_IDEP = 6, 9, 15, 16


class SacTrace:
    """One SAC trace; data are held as float64."""

    __slots__ = ("data", "fhdr", "ihdr", "khdr", "path")

    def __init__(self, data, fhdr, ihdr, khdr, path=""):
        self.data = data
        self.fhdr = fhdr
        self.ihdr = ihdr
        self.khdr = khdr
        self.path = path

    @property
    def delta(self) -> float:
        return float(self.fhdr[F_DELTA])

    @property
    def npts(self) -> int:
        return int(self.ihdr[I_NPTS])

    @property
    def b(self) -> float:
        return float(self.fhdr[F_B])

    @property
    def o(self) -> float:
        return float(self.fhdr[F_O])

    @property
    def station(self) -> str:
        return self.khdr[0].strip()

    @property
    def kcmpnm(self) -> str:
        return self.khdr[20].strip()

    def get(self, word: int, default=None):
        v = float(self.fhdr[word])
        return default if abs(v - FUNDEF) < 1e-3 else v


def read_sac(path: str, headonly: bool = False) -> SacTrace:
    """Read a SAC binary file (little or big endian)."""
    with open(path, "rb") as fh:
        raw = fh.read(HDR_BYTES) if headonly else fh.read()
    if len(raw) < HDR_BYTES:
        raise ValueError(f"{path}: too short ({len(raw)} bytes) for a SAC header")

    for endian in ("<", ">"):
        nvhdr = np.frombuffer(raw, dtype=endian + "i4", count=1, offset=(70 + I_NVHDR) * 4)[0]
        if nvhdr in (6, 7):
            break
    else:
        raise ValueError(f"{path}: NVHDR is neither 6 nor 7 - not a SAC file")

    fhdr = np.frombuffer(raw, dtype=endian + "f4", count=70, offset=0)
    ihdr = np.frombuffer(raw, dtype=endian + "i4", count=40, offset=280)
    ktxt = raw[440:HDR_BYTES].decode("ascii", errors="replace")
    khdr = [ktxt[0:8], ktxt[8:16], ktxt[16:24]] + [ktxt[i:i + 8] for i in range(24, 192, 8)]

    npts = int(ihdr[I_NPTS])
    if headonly:
        data = np.empty(0)
    else:
        data = np.frombuffer(raw, dtype=endian + "f4", count=npts, offset=HDR_BYTES)
        if data.size != npts:
            raise ValueError(f"{path}: NPTS={npts} but only {data.size} samples present")
        data = data.astype(np.float64)
    return SacTrace(data, fhdr.copy(), ihdr.copy(), khdr, path)


def write_sac(path: str, data, delta: float, template: SacTrace | None = None, **hdr) -> None:
    """Write a little-endian SAC file, inheriting the header of ``template`` if given.

    Extra header values can be passed as keywords, e.g. b=0.0, kcmpnm="ZS".
    """
    data = np.asarray(data, dtype=np.float32)
    if template is not None:
        fhdr = template.fhdr.astype("<f4").copy()
        ihdr = template.ihdr.astype("<i4").copy()
        khdr = list(template.khdr)
    else:
        fhdr = np.full(70, FUNDEF, dtype="<f4")
        ihdr = np.full(40, IUNDEF, dtype="<i4")
        khdr = ["-12345 "] * 24
        ihdr[I_NVHDR] = 6
        ihdr[I_IFTYPE] = 1     # ITIME
        ihdr[I_IDEP] = 7       # IVEL (nm/s)
        fhdr[F_B] = 0.0

    fhdr[F_DELTA] = delta
    ihdr[I_NPTS] = data.size
    fhdr[F_DEPMIN] = data.min() if data.size else FUNDEF
    fhdr[F_DEPMAX] = data.max() if data.size else FUNDEF
    fhdr[F_DEPMEN] = data.mean(dtype=np.float64) if data.size else FUNDEF
    # LEVEN / LPSPOL / LOVROK / LCALDA = TRUE
    ihdr[35:39] = 1

    name2word = {"b": F_B, "o": F_O, "stla": F_STLA, "stlo": F_STLO, "stel": F_STEL,
                 "stdp": F_STDP, "evla": F_EVLA, "evlo": F_EVLO, "evdp": F_EVDP,
                 "mag": F_MAG, "dist": F_DIST, "az": F_AZ, "baz": F_BAZ,
                 "cmpaz": F_CMPAZ, "cmpinc": F_CMPINC}
    kname2idx = {"kstnm": 0, "kcmpnm": 20, "knetwk": 21}
    for key, val in hdr.items():
        k = key.lower()
        if k in name2word:
            fhdr[name2word[k]] = float(val)
        elif k == "kevnm":      # 16 bytes = two 8-byte blocks
            khdr[1], khdr[2] = f"{val[:8]:<8s}", f"{val[8:16]:<8s}"
        elif k in kname2idx:
            khdr[kname2idx[k]] = f"{val:<8.8s}"
        elif k in {f"user{i}" for i in range(10)}:
            fhdr[F_USER0 + int(k[4:])] = float(val)
        elif k.startswith("nz"):
            ihdr[{"nzyear": I_NZYEAR, "nzjday": I_NZJDAY, "nzhour": I_NZHOUR,
                  "nzmin": I_NZMIN, "nzsec": I_NZSEC, "nzmsec": I_NZMSEC}[k]] = int(val)
        else:
            raise KeyError(f"unsupported SAC header: {key}")
    fhdr[F_E] = float(fhdr[F_B]) + (data.size - 1) * delta   # after B may have been changed

    # KEVNM is 16 bytes, the others 8 bytes
    ktxt = f"{khdr[0]:<8.8s}{khdr[1]:<8.8s}{khdr[2]:<8.8s}" + "".join(f"{k:<8.8s}" for k in khdr[3:24])
    with open(path, "wb") as fh:
        fh.write(fhdr.tobytes())
        fh.write(ihdr.tobytes())
        fh.write(ktxt.encode("ascii", errors="replace"))
        fh.write(data.tobytes())
