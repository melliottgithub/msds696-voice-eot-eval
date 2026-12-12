"""
baselines.py - trivial and cheap baselines the transformer must beat.
All learned baselines use 5-fold GroupKFold by DIALOGUE id (the 6 language versions of a dialogue
stay on the same side), producing out-of-fold probabilities for all 6718 items, so they can be
scored on exactly the same item sets as the checkpoints (engine val split, full set, per language).

  B0 always-HOLD                         causal     (p = 0)
  B1 pause-length threshold              NOT causal (uses the length of the pause = the future)
  B2 LR on pause length                  NOT causal
  B3 LR on causal metadata               causal     (time since clip start, pause index, speech-run length,
                                                     previous pause length, words so far, gap since last word, language)
  B4 LR on causal acoustic features      causal     (log-mel stats of the last 1 s + RMS envelope of the last 2 s)
  B5 GBM on B3+B4 features               causal
  B6 GBM on B3+B4+pause length           NOT causal (upper reference)
"""
import json

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (CACHE, LANGS, MAX_CTX, RESULTS, SR, bootstrap_auroc_ci, classification_summary, load_cache)
from model import MelSpectrogramFrontend

device = "cuda" if torch.cuda.is_available() else "cpu"
win, items = load_cache()
N = len(items)
y = np.array([it["is_eot"] for it in items])
import sys
PROPER = "--proper" in sys.argv[1:]   # groups.py: reconstructed call ids for the 5 flat languages
if PROPER:
    from groups import dialogue_keys
    groups = np.array(dialogue_keys(items))
else:
    groups = np.array([it["dialog"] for it in items])
SUFFIX = "_proper" if PROPER else ""
convs = np.array([it["conv"] for it in items])
val_idx = np.load(f"{CACHE}/engine_val_idx.npy")
lang_oh = np.array([[1.0 if it["lang"] == l else 0.0 for l in LANGS] for it in items])

meta = np.array([[it["start"], it["i"], it["speech_run"], it["prev_pause_len"], it["words_before"],
                  it["gap_since_last_word"], np.log1p(it["start"]), np.log1p(it["speech_run"])] for it in items])
meta = np.hstack([meta, lang_oh])
pause_len = np.array([it["pause_len"] for it in items])[:, None]

# ---- acoustic features (causal: only audio before the pause start)
frontend = MelSpectrogramFrontend().to(device)
feats = []
with torch.no_grad():
    for b in range(0, N, 512):
        w = torch.from_numpy(np.ascontiguousarray(win[b:b + 512])).to(device).float() / 32768.0
        last1 = w[:, MAX_CTX - SR:]                       # last 1 s
        mel = frontend(last1)                              # [B, T, 80]
        m5 = mel[:, -5:, :].mean(1)
        m25 = mel[:, -25:, :].mean(1)
        mall = mel.mean(1)
        sd = mel.std(1)
        slope = m5 - mel[:, -25:-5, :].mean(1)
        fe = mel.mean(2)                                   # frame energy proxy [B, T]
        fe_last = fe[:, -10:]
        rms2 = w[:, MAX_CTX - 2 * SR:].reshape(w.size(0), 20, -1).pow(2).mean(2).sqrt()  # 20 x 100 ms over last 2 s
        rms2 = torch.log(rms2 + 1e-5)
        feats.append(torch.cat([m5, m25, mall, sd, slope, fe_last, rms2], 1).cpu().numpy())
acoustic = np.vstack(feats)
print("acoustic features:", acoustic.shape)

gkf = GroupKFold(n_splits=5)


def oof(model_fn, X):
    p = np.zeros(N)
    for tr, te in gkf.split(X, y, groups):
        m = model_fn()
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


lr = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
gbm = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             l2_regularization=1.0, random_state=0)

probs = {
    "B0_always_hold": np.zeros(N),
    "B1_pause_len_score": (pause_len[:, 0] / pause_len.max()),
    "B2_lr_pause_len": oof(lr, pause_len),
    "B3_lr_causal_meta": oof(lr, meta),
    "B4_lr_causal_acoustic": oof(lambda: lr(0.2), acoustic),
    "B5_gbm_causal_meta_acoustic": oof(gbm, np.hstack([meta, acoustic])),
    "B6_gbm_noncausal_plus_pause_len": oof(gbm, np.hstack([meta, acoustic, pause_len])),
}
causal = {"B0_always_hold": True, "B1_pause_len_score": False, "B2_lr_pause_len": False,
          "B3_lr_causal_meta": True, "B4_lr_causal_acoustic": True,
          "B5_gbm_causal_meta_acoustic": True, "B6_gbm_noncausal_plus_pause_len": False}

rows = {}
for k, p in probs.items():
    r = dict(causal=causal[k])
    r["val"] = classification_summary(y[val_idx], p[val_idx])
    r["full"] = classification_summary(y, p)
    r["val_auroc_ci95"] = bootstrap_auroc_ci(y[val_idx], p[val_idx], convs[val_idx]) if k != "B0_always_hold" else [0.5, 0.5]
    r["per_lang_val_auroc"] = {}
    for l in LANGS:
        sel = np.array([j for j in val_idx if items[j]["lang"] == l])
        r["per_lang_val_auroc"][l] = classification_summary(y[sel], p[sel])["auroc"]
    rows[k] = r
    v = r["val"]
    print(f"{k:34s} causal={causal[k]!s:5} val AUROC={v['auroc']:.3f} CI={r['val_auroc_ci95'][0]:.3f}-{r['val_auroc_ci95'][1]:.3f} "
          f"AP={v['ap']:.3f} acc@0.5={v['acc_05']:.3f} bestF1={v['best_f1']:.3f}@{v['best_f1_t']} bestAcc={v['best_acc']:.3f}@{v['best_acc_t']} "
          f"| full AUROC={r['full']['auroc']:.3f}")

np.savez_compressed(f"{CACHE}/baseline_probs{SUFFIX}.npz", **probs)
with open(f"{RESULTS}/baselines{SUFFIX}.json", "w") as f:
    json.dump(rows, f, indent=1)
print("saved", f"{RESULTS}/baselines{SUFFIX}.json")
