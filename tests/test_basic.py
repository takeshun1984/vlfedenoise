"""Quick checks without external data:  python -m unittest discover tests"""
import contextlib
import io
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import denoise_continuous  # noqa: E402
import denoise_event  # noqa: E402
from vlfedenoise import sac  # noqa: E402
from vlfedenoise.cli import find_stations  # noqa: E402
from vlfedenoise.denoise import sliding_denoise  # noqa: E402
from vlfedenoise.donet import donet_angle, rotate_donet  # noqa: E402

TIME = dict(nzyear=2016, nzjday=101, nzhour=0, nzmin=0, nzsec=0, nzmsec=0)


class TmpDir(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def path(self, *p):
        return os.path.join(self.d, *p)


class TestSac(TmpDir):
    def test_header(self):
        x = np.arange(100.0)
        sac.write_sac(self.path("a"), x, 0.5, b=100.0)
        t = sac.read_sac(self.path("a"))
        t.khdr[5] = "\ufffd" * 8                      # non-ASCII bytes in the input header
        sac.write_sac(self.path("b"), x + 1, 0.5, template=t, b=0.0, kevnm="ABCDEFGHIJKL", user9=3.0)
        r = sac.read_sac(self.path("b"))
        np.testing.assert_array_equal(r.data, x + 1)
        self.assertAlmostEqual(float(r.fhdr[sac.F_E]), 49.5)
        self.assertAlmostEqual(float(r.fhdr[sac.F_DEPMEN]), 50.5)
        self.assertEqual((r.khdr[1] + r.khdr[2]).strip(), "ABCDEFGHIJKL")
        with self.assertRaises(KeyError):
            sac.write_sac(self.path("c"), x, 0.5, user10=1.0)

    def test_big_endian(self):
        x = np.arange(10.0)
        sac.write_sac(self.path("a"), x, 0.5)
        with open(self.path("a"), "rb") as fh:
            raw = fh.read()
        big = (np.frombuffer(raw[:440], "<i4").astype(">i4").tobytes() + raw[440:632]
               + np.frombuffer(raw[632:], "<f4").astype(">f4").tobytes())
        with open(self.path("b"), "wb") as fh:
            fh.write(big)
        np.testing.assert_array_equal(sac.read_sac(self.path("b")).data, x)


class TestDonet(unittest.TestCase):
    def test_angle(self):
        self.assertEqual(donet_angle("M.KMB05"), 155)
        for bad in ("KM", "KMA05", "KMA00", "N.ABC01"):
            with self.assertRaises(KeyError):
                donet_angle(bad)

    def test_rotation(self):
        x, y = np.random.default_rng(0).standard_normal((2, 50))
        e, n = rotate_donet(x, y, "KMB05")
        np.testing.assert_allclose(e ** 2 + n ** 2, x ** 2 + y ** 2)


class TestDenoise(TmpDir):
    def write(self, folder, sta, comps, skip=0.0, nan=False, pattern="{station}.{comp}.sac"):
        os.makedirs(self.path(folder), exist_ok=True)
        rng = np.random.default_rng(1)
        for i, c in enumerate(comps):
            x = rng.standard_normal(2400)
            if nan and i == 0:
                x[100] = np.nan
            sac.write_sac(self.path(folder, pattern.format(station=sta, comp=c)), x, 0.5,
                          b=skip if i == 2 else 0.0, cmpaz=155.0, **TIME)

    def run_event(self, folder, *args):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            denoise_event.main(["--in-dir", self.path(folder), "--out-dir", self.path("out"),
                                "--device", "cpu", *args])
        return err.getvalue()

    def test_component_codes(self):
        self.write("in", "N.ABC01", ("BHZ", "BHN", "BHE"))
        self.run_event("in", "--comps", "BHZ,BHN,BHE")
        names = [sac.read_sac(self.path("out", f"N.ABC01.{c}.signal.sac")).kcmpnm for c in ("BHZ", "BHN", "BHE")]
        self.assertEqual(names, ["BHZS", "BHNS", "BHES"])

    def test_rotated_header(self):
        self.write("in", "M.KMB05", "ZYX")
        self.run_event("in", "--rotate-donet")
        for c, az in (("Z", 155.0), ("Y", 0.0), ("X", 90.0)):
            for kind in ("input", "signal", "noise"):
                t = sac.read_sac(self.path("out", f"M.KMB05.{c}.{kind}.sac"))
                self.assertEqual(float(t.fhdr[sac.F_CMPAZ]), az)

    def test_bad_station_is_skipped(self):
        self.write("in", "A", "ZYX", nan=True)
        self.write("in", "B", "ZYX", skip=5.0)
        self.write("in", "C", "ZYX", skip=0.01)       # within the tolerance
        err = self.run_event("in")
        self.assertIn("A: skipped", err)
        self.assertIn("B: skipped", err)
        self.assertEqual({f[0] for f in os.listdir(self.path("out"))}, {"C"})

    def test_pattern_component_first(self):
        self.write("in[1]", "KMB05", "ZYX", pattern="{comp}.{station}.sac")
        self.assertEqual(find_stations(self.path("in[1]"), "{comp}.{station}.sac", "Z"), ["KMB05"])

    def test_hop_and_same_names(self):
        with self.assertRaises(SystemExit):
            self.run_event("in", "--hop-sec", "600")
        with self.assertRaises(ValueError):
            sliding_denoise(np.zeros((3, 2400)), None, "cpu", hop=0)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            denoise_continuous.main(["2016/0410", "2017/0410", "--out-root", self.path("out")])


if __name__ == "__main__":
    unittest.main()
