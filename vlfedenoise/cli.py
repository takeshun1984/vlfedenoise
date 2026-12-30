"""Shared command-line driver for scripts/denoise_event.py and scripts/denoise_continuous.py."""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import sys
import time

import numpy as np
import torch

from .donet import rotate_donet
from .model import load_model
from .sac import read_sac, write_sac
from .denoise import denoise_3c

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(HERE, "model", "vlfe_denoiser.pt")
MAX_START_DIFF = 0.1   # [s] allowed difference of the start times of the three components


def add_common_args(ap, hop_default=75.0):
    ap.add_argument("--model", default=DEFAULT_MODEL, help="weights file (default: %(default)s)")
    ap.add_argument("--stations", nargs="*", default=None,
                    help="station names as in the file names (default: all found)")
    ap.add_argument("--exclude", nargs="*", default=["M.KMC21"],
                    help="stations to skip (default: M.KMC21, orientation not corrected)")
    ap.add_argument("--pattern", default="{station}.{comp}.sac",
                    help="file name pattern inside an input directory (default: %(default)s)")
    ap.add_argument("--comps", default="Z,Y,X",
                    help="component codes for up, north, east in the file names (default: %(default)s)")
    ap.add_argument("--hop-sec", type=float, default=hop_default,
                    help="shift of the 400 s windows [s] (default: %(default)s)")
    ap.add_argument("--no-input", action="store_true", help="do not write the preprocessed input")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    ap.add_argument("--batch-size", type=int, default=32)


def find_stations(in_dir, pattern, comp_up):
    pre, post = (s.format(comp=comp_up) for s in pattern.split("{station}"))
    g = os.path.join(glob.escape(in_dir), glob.escape(pre) + "*" + glob.escape(post))
    names = []
    for p in sorted(glob.glob(g)):
        b = os.path.basename(p)
        names.append(b[len(pre):len(b) - len(post)])
    return names


def start_offset(a, b):
    """Start time of trace b minus that of trace a [s]; None if the reference times are not comparable."""
    ra, rb = ([int(v) for v in t.ihdr[:6]] for t in (a, b))
    if ra == rb:
        return b.b - a.b
    if min(ra + rb) < 0:            # reference time not set in one of the headers
        return None
    ta, tb = (datetime.datetime(y, 1, 1) + datetime.timedelta(days=j - 1, hours=h, minutes=m, seconds=s,
                                                              milliseconds=ms)
              for y, j, h, m, s, ms in (ra, rb))
    return (tb - ta).total_seconds() + b.b - a.b


def read_3c(in_dir, sta, pattern, comps, rotate):
    """Return x (3, n) in U, N, E order, sampling rate, and the SAC traces (templates)."""
    paths = [os.path.join(in_dir, pattern.format(station=sta, comp=c)) for c in comps]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    tr = [read_sac(p) for p in paths]
    if any(not t.delta > 0 for t in tr):
        raise ValueError("DELTA is not positive")
    rates = {round(1.0 / t.delta, 4) for t in tr}   # DELTA is single precision in SAC
    if len(rates) != 1:
        raise ValueError(f"{sta}: components have different sampling rates {rates}")
    off = [start_offset(tr[0], t) for t in tr[1:]]
    if any(d is None or abs(d) > MAX_START_DIFF for d in off):
        raise ValueError("components do not start at the same time")
    n = min(t.npts for t in tr)
    x = np.stack([t.data[:n] for t in tr])
    if rotate:
        east, north = rotate_donet(x[2], x[1], sta)
        x = np.stack([x[0], north, east])
    return x, rates.pop(), tr


def process_dir(in_dir, out_dir, model, cfg, device, a, rotate):
    comps = a.comps.split(",")
    if len(comps) != 3:
        raise SystemExit("--comps needs three codes (up, north, east)")
    stas = a.stations or find_stations(in_dir, a.pattern, comps[0])
    excl = set(a.exclude or [])
    stas = [s for s in stas if s not in excl]
    if not stas:
        print(f"[WARN] {in_dir}: no stations found", file=sys.stderr)
        return 0
    os.makedirs(out_dir, exist_ok=True)
    rate = cfg["preprocess"]["rate_hz"]
    done = 0
    for sta in stas:
        try:
            t0 = time.time()
            x, r_in, tr = read_3c(in_dir, sta, a.pattern, comps, rotate)
            xp, sig, noi = denoise_3c(x, r_in, model, cfg, device, a.hop_sec, a.batch_size)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"[WARN] {sta}: skipped ({e})", file=sys.stderr)
            continue
        for i, c in enumerate(comps):
            # after rotation the horizontals point to north and east, whatever the input header says
            hdr = {"cmpaz": (0.0, 90.0)[i - 1], "cmpinc": 90.0} if rotate and i > 0 else {}
            for kind, arr in (("signal", sig), ("noise", noi)):
                write_sac(os.path.join(out_dir, f"{sta}.{c}.{kind}.sac"), arr[i], 1.0 / rate,
                          template=tr[i], kcmpnm=f"{c[:7]}{kind[:1].upper()}", **hdr)
            if not a.no_input:
                write_sac(os.path.join(out_dir, f"{sta}.{c}.input.sac"), xp[i], 1.0 / rate,
                          template=tr[i], **hdr)
        print(f"{sta}: {x.shape[1] / r_in / 3600:.2f} h at {r_in:g} Hz -> {out_dir} "
              f"({time.time() - t0:.1f} s)", flush=True)
        done += 1
    return done


def setup(a):
    if a.threads:
        torch.set_num_threads(a.threads)
    model, cfg, device = load_model(a.model, a.device)
    n_win, rate = cfg["window"]["n_samples"], cfg["preprocess"]["rate_hz"]
    if not 1 <= int(round(a.hop_sec * rate)) <= n_win:
        raise SystemExit(f"--hop-sec must be {1 / rate:g} to {n_win / rate:g}")
    if a.batch_size < 1:
        raise SystemExit("--batch-size must be 1 or more")
    print(f"model {os.path.basename(a.model)} on {device}", flush=True)
    return model, cfg, device
