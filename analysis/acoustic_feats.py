"""
acoustic_feats.py - causal acoustic statistics for every pause (audio BEFORE the pause start only), cached.
430 dims: log-mel means over the last 0.1 s / 0.5 s / 1 s, 1 s std, slope (last 0.1 s minus the 0.4 s before),
frame energy of the last 10 frames, and a 20 x 100 ms log-RMS envelope over the last 2 s.
"""
import os

import numpy as np
import torch

from common import CACHE, MAX_CTX, SR, load_cache
from model import MelSpectrogramFrontend

PATH = f"{CACHE}/acoustic_feats.npy"


def get():
    if os.path.exists(PATH):
        return np.load(PATH)
    win, items = load_cache()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = MelSpectrogramFrontend().to(dev)
    out = []
    with torch.no_grad():
        for b in range(0, len(items), 512):
            w = torch.from_numpy(np.ascontiguousarray(win[b:b + 512])).to(dev).float() / 32768.0
            mel = fe(w[:, MAX_CTX - SR:])
            m5, m25, mall, sd = mel[:, -5:, :].mean(1), mel[:, -25:, :].mean(1), mel.mean(1), mel.std(1)
            slope = m5 - mel[:, -25:-5, :].mean(1)
            fe_last = mel.mean(2)[:, -10:]
            rms2 = torch.log(w[:, MAX_CTX - 2 * SR:].reshape(w.size(0), 20, -1).pow(2).mean(2).sqrt() + 1e-5)
            out.append(torch.cat([m5, m25, mall, sd, slope, fe_last, rms2], 1).cpu().numpy())
    a = np.vstack(out)
    np.save(PATH, a)
    return a


if __name__ == "__main__":
    a = get()
    print(a.shape, np.isnan(a).sum())
