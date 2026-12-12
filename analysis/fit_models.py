"""
fit_models.py - out-of-fold (OOF) predictions of the non-transformer models on the shared dialogue-grouped folds.

  timing_gbm            GBM on causal timing only (span index, previous pause length, speech run, time in clip) + language
  acoustic_gbm          GBM on 430 causal acoustic statistics (+ language)
  acoustic_timing_gbm   acoustic + timing
  text_<vis>_<p>        LR on hashed text n-grams + scaled dense text/timing features;  vis in {official, lag0}, p in {punct, nopunct}
  featfusion_gbm        GBM on acoustic + timing + dense text features (official visibility, with punctuation)

Hyper-parameters are fixed except the LR strength C, which is picked per outer fold by an inner 3-fold group CV on the
training dialogues only. Test folds are never used for fitting, selection or scaling.
"""
import zlib

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import acoustic_feats
import text_feats
from common import CACHE, LANGS, load_cache
from protocol import get_folds

items, keys, fold = get_folds()
N = len(items)
y = np.array([it["is_eot"] for it in items])
lang_oh = np.array([[1.0 if it["lang"] == l else 0.0 for l in LANGS] for it in items])
timing = np.array([[it["i"], it["prev_pause_len"], it["speech_run"], it["start"], np.log1p(it["start"])] for it in items])
acoustic = acoustic_feats.get()
inner = np.array([zlib.crc32(k.encode()) % 3 for k in keys])
CS = [0.02, 0.05, 0.1, 0.3, 1.0]


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          min_samples_leaf=30, random_state=0)


def oof_gbm(F):
    p = np.zeros(N)
    for k in range(5):
        tr, te = fold != k, fold == k
        p[te] = gbm().fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
    return p


def make_design(Xh, D, tr_idx, other_idx):
    sc = StandardScaler().fit(D[tr_idx])
    f = lambda idx: sp.hstack([Xh[idx], sp.csr_matrix(np.clip(sc.transform(D[idx]), -5, 5))], format="csr")
    return f(tr_idx), f(other_idx)


def oof_lr(Xh, D):
    p = np.zeros(N)
    chosen = []
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        te = np.flatnonzero(fold == k)
        best_c, best_a = None, -1
        for C in CS:
            pred = np.zeros(len(tr))
            for g in range(3):
                itr, iva = tr[inner[tr] != g], tr[inner[tr] == g]
                Xa, Xb = make_design(Xh, D, itr, iva)
                pred[inner[tr] == g] = LogisticRegression(C=C, max_iter=3000).fit(Xa, y[itr]).predict_proba(Xb)[:, 1]
            a = roc_auc_score(y[tr], pred)
            if a > best_a:
                best_c, best_a = C, a
        Xa, Xb = make_design(Xh, D, tr, te)
        p[te] = LogisticRegression(C=best_c, max_iter=3000).fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
        chosen.append(best_c)
    return p, chosen


out = {}
def report(name, p, extra=""):
    out[name] = p
    per = " ".join(f"{l}:{roc_auc_score(y[[it['lang'] == l for it in items]], p[[it['lang'] == l for it in items]]):.2f}" for l in LANGS)
    print(f"{name:34s} OOF AUROC {roc_auc_score(y, p):.4f}   {per} {extra}", flush=True)


report("timing_gbm", oof_gbm(np.hstack([timing, lang_oh])))
report("acoustic_gbm", oof_gbm(np.hstack([acoustic, lang_oh])))
report("acoustic_timing_gbm", oof_gbm(np.hstack([acoustic, timing, lang_oh])))

dense_cache = {}
for mode in ("official", "lag0"):
    for punct in (True, False):
        Xh, D, _ = text_feats.build(items, mode, punct)
        dense_cache[(mode, punct)] = D
        p, chosen = oof_lr(Xh, D)
        report(f"text_{mode}_{'punct' if punct else 'nopunct'}", p, f"C={chosen}")

D_off = dense_cache[("official", True)]
report("featfusion_gbm", oof_gbm(np.hstack([acoustic, D_off, lang_oh])))

np.savez_compressed(f"{CACHE}/oof_models.npz", **out)
print("saved", f"{CACHE}/oof_models.npz")
