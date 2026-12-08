#!/usr/bin/env python
"""Denoise event records: split them into VLFE signal and noise (one directory of SAC files).

Each station needs three SAC files (up, north, east) of velocity, e.g.
    <in-dir>/M.KMB05.Z.sac  M.KMB05.Y.sac  M.KMB05.X.sac      (Z = up, Y = north, X = east)
Any length and any sampling rate that is a rational multiple of 2 Hz.
Outputs per station and component (2 Hz):
    <out-dir>/<station>.<comp>.signal.sac   denoised VLFE signal
    <out-dir>/<station>.<comp>.noise.sac    estimated noise
    <out-dir>/<station>.<comp>.input.sac    preprocessed input (0.01-0.1 Hz)

Example:
    python scripts/denoise_event.py --in-dir data/202012120943 --out-dir out/202012120943
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlfedenoise.cli import add_common_args, process_dir, setup  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="directory with the SAC files of one event")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rotate-donet", action="store_true",
                    help="rotate DONET horizontals from the sensor frame to north/east")
    add_common_args(ap)
    a = ap.parse_args(argv)
    model, cfg, device = setup(a)
    n = process_dir(a.in_dir, a.out_dir, model, cfg, device, a, a.rotate_donet)
    print(f"{n} stations done")


if __name__ == "__main__":
    main()
