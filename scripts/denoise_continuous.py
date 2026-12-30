#!/usr/bin/env python
"""Denoise continuous records: split them into VLFE signal and noise (e.g. one directory per day).

Each input directory holds three SAC files per station (up, north, east) of velocity,
for example day-long 25 Hz DONET records. The record is resampled to 2 Hz, band-passed
(0.01-0.1 Hz) and denoised with 400 s windows shifted by 75 s, overlap-added with a
Hann taper. Outputs go to <out-root>/<name of the input directory>/ with the same
file names as scripts/denoise_event.py.

Records distributed by NIED keep the DONET horizontals in the sensor frame; use
--rotate-donet to rotate them to north/east (as for the training data).

Data gaps: fill or cut them before denoising. Zero-filled gaps and steps produce
transients in the 0.01-0.1 Hz band that the denoiser may pass to the signal output
within a few hundred seconds of the gap.

Example:
    python scripts/denoise_continuous.py data/20160410 data/20160411 \\
        --out-root out/continuous --rotate-donet --threads 8

Each directory is denoised independently; consecutive days are not joined.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlfedenoise.cli import add_common_args, process_dir, setup  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dirs", nargs="+", help="input directories (e.g. one per day)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rotate-donet", action="store_true",
                    help="rotate DONET horizontals from the sensor frame to north/east")
    add_common_args(ap)
    a = ap.parse_args(argv)
    names = [os.path.basename(os.path.abspath(d)) for d in a.in_dirs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        ap.error(f"input directories with the same name ({', '.join(dup)}) would overwrite each other; "
                 "run them separately with different --out-root")
    model, cfg, device = setup(a)
    for d, name in zip(a.in_dirs, names):
        out = os.path.join(a.out_root, name)
        n = process_dir(d, out, model, cfg, device, a, a.rotate_donet)
        print(f"{d}: {n} stations done", flush=True)


if __name__ == "__main__":
    main()
