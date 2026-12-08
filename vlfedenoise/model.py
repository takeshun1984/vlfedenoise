"""1-D convolutional U-Net that returns (signal, noise) for a 3-component window."""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def _act(name):
    return {"relu": nn.ReLU, "gelu": nn.GELU, "elu": nn.ELU}[name]()


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, stride, act, transpose=False):
        super().__init__()
        pad = kernel // 2
        if transpose:
            self.conv = nn.ConvTranspose1d(c_in, c_out, kernel, stride,
                                           padding=pad, output_padding=stride - 1)
        else:
            self.conv = nn.Conv1d(c_in, c_out, kernel, stride, padding=pad)
        self.norm = nn.BatchNorm1d(c_out)
        self.act = _act(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ConvAE(nn.Module):
    """Input (B, 3, n_in) is padded to n_pad (reflect), encoded with ``depth``
    stride-2 convolutions, decoded with skip connections, and cropped back.
    Output: signal (B, 3, n_in) and noise (B, 3, n_in)."""

    def __init__(self, n_in=800, n_pad=832, pad_mode="reflect", n_comp=3,
                 base_channels=32, depth=6, kernel=9, act="gelu",
                 output_mode="free", skip=True):
        super().__init__()
        if output_mode != "free":
            raise ValueError("only output_mode='free' is supported")
        self.n_in, self.n_pad, self.pad_mode = int(n_in), int(n_pad), pad_mode
        self.pad_left = (self.n_pad - self.n_in) // 2
        self.pad_right = self.n_pad - self.n_in - self.pad_left
        self.skip, self.n_comp, self.depth = skip, n_comp, depth

        chans = [n_comp] + [base_channels * (2 ** min(i, 3)) for i in range(depth)]
        self.chans = chans
        self.enc = nn.ModuleList([
            ConvBlock(chans[i], chans[i + 1], kernel, 2, act) for i in range(depth)])
        self.bottleneck = nn.Sequential(
            nn.Conv1d(chans[-1], chans[-1], kernel, 1, kernel // 2),
            nn.BatchNorm1d(chans[-1]), _act(act))
        dec, c_in = [], chans[depth]
        for i in range(depth):
            c_out = chans[depth - 1 - i] if i < depth - 1 else base_channels
            dec.append(ConvBlock(c_in, c_out, kernel, 2, act, transpose=True))
            c_in = c_out + (chans[depth - 1 - i] if skip else 0)
        self.dec = nn.ModuleList(dec)
        self.head = nn.Conv1d(c_in, 2 * n_comp, kernel, 1, kernel // 2)

    def forward(self, x):
        h = F.pad(x, (self.pad_left, self.pad_right), mode=self.pad_mode)
        feats = []
        for blk in self.enc:
            feats.append(h)
            h = blk(h)
        h = self.bottleneck(h)
        for i, blk in enumerate(self.dec):
            h = blk(h)
            if self.skip:
                h = torch.cat([h, feats[self.depth - 1 - i]], dim=1)
        raw = self.head(h)[..., self.pad_left:self.pad_left + self.n_in]
        c = self.n_comp
        return raw[:, :c], raw[:, c:2 * c]


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        try:
            if torch.cuda.get_device_capability(0)[0] >= 7:
                return torch.device("cuda")
            print("[INFO] GPU too old for current PyTorch; using CPU", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"[INFO] CUDA check failed ({e}); using CPU", file=sys.stderr)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path, device="auto"):
    """Load the released weights. Returns (model, config, device)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    w = ck["window"]
    model = ConvAE(n_in=w["n_samples"], n_pad=w["n_samples_padded"],
                   pad_mode=w["pad_mode"], **ck["model_cfg"]["arch"])
    model.load_state_dict(ck["model"])
    dev = pick_device(device)
    model.to(dev).eval()
    cfg = {"window": w, "preprocess": ck["preprocess"], "version": ck.get("version")}
    return model, cfg, dev
