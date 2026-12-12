"""
causality_checks.py - leakage probes for the out-of-fold numbers. Each probe is designed so that a leak would
show up as a number clearly above what it should be:

  P1 label shuffle      labels permuted within each language (base rates kept). A clean pipeline must score ~0.50.
  P2 coarse folds       the flat-id languages regrouped into blocks of 50 consecutive ids (en: blocks of 50 dialogue
                        numbers). If our reconstructed call groups let turns of one call straddle folds, coarser
                        groups remove that leak and the score DROPS. A material drop (> 0.01) means leakage.
  P3 positive control   the TRUE pause length (a future quantity) is added. It must light the pipeline up (~0.93),
                        proving the probes can detect a leak of the kind we are worried about.
  P4 stacking           parameter-free mean of logits vs the fitted level-2 LR, on the same OOF predictions.
  P5 visibility         every visible word for every item ends at or before the decision cutoff (official and lag0).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import acoustic_feats
import text_feats
from common import CACHE, LANGS
from protocol import get_folds, make_folds

items, keys, fold = get_folds()
N = len(items)
y = np.array([it["is_eot"] for it in items])
plen = np.array([it["pause_len"] for it in items])
langs = np.array([it["lang"] for it in items])
lang_oh = np.array([[1.0 if it["lang"] == l else 0.0 for l in LANGS] for it in items])
timing = np.array([[it["i"], it["prev_pause_len"], it["speech_run"], it["start"], np.log1p(it["start"])] for it in items])
acoustic = acoustic_feats.get()
F_AT = np.hstack([acoustic, timing, lang_oh])


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          min_samples_leaf=30, random_state=0)


def oof(F, labels, fo):
    p = np.zeros(N)
    for k in range(5):
        tr, te = fo != k, fo == k
        p[te] = gbm().fit(F[tr], labels[tr]).predict_proba(F[te])[:, 1]
    return p


results = {}
# ---------------------------------------------------------------- P1 label shuffle
rng = np.random.default_rng(123)
y_sh = y.copy()
for l in LANGS:
    idx = np.flatnonzero(langs == l)
    y_sh[idx] = rng.permutation(y[idx])
p_sh = oof(F_AT, y_sh, fold)
results["P1_shuffled_labels_auroc"] = roc_auc_score(y_sh, p_sh)
print(f"P1 shuffled labels, acoustic+timing GBM: AUROC {results['P1_shuffled_labels_auroc']:.4f}  (must be ~0.50)", flush=True)

# ---------------------------------------------------------------- P2 coarse folds (blocks of 50 ids / dialogue numbers)
coarse = []
for it in items:
    parts = it["conv"].split("__")
    if len(parts) >= 3:                       # en: en__<dialogue>__user_turn_<n>; dialogue is "a_b": use a // 50
        coarse.append(f"{it['lang']}:{int(parts[1].split('_')[0]) // 50}")
    else:                                     # flat: <lang>__<int>
        coarse.append(f"{it['lang']}:{int(parts[1]) // 50}")
coarse = np.array(coarse)
fold_c = np.array(make_folds(items, coarse))
for name, F in [("acoustic+timing GBM", F_AT)]:
    p_fine = oof(F, y, fold)
    p_coarse = oof(F, y, fold_c)
    results[f"P2_{name}_fine"] = roc_auc_score(y, p_fine)
    results[f"P2_{name}_coarse"] = roc_auc_score(y, p_coarse)
    print(f"P2 {name}: fine groups ({len(set(keys))}) AUROC {results[f'P2_{name}_fine']:.4f} | "
          f"coarse blocks ({len(set(coarse))}) AUROC {results[f'P2_{name}_coarse']:.4f}  "
          f"(drop {results[f'P2_{name}_fine'] - results[f'P2_{name}_coarse']:+.4f}; > +0.01 would indicate leakage)", flush=True)

_, D_off, _ = text_feats.build(items, "official", True)
F_FUSE = np.hstack([acoustic, D_off, lang_oh])
p_f = oof(F_FUSE, y, fold)
p_fc = oof(F_FUSE, y, fold_c)
results["P2_featfusion_fine"] = roc_auc_score(y, p_f)
results["P2_featfusion_coarse"] = roc_auc_score(y, p_fc)
print(f"P2 featfusion GBM: fine AUROC {results['P2_featfusion_fine']:.4f} | coarse AUROC {results['P2_featfusion_coarse']:.4f} "
      f"(drop {results['P2_featfusion_fine'] - results['P2_featfusion_coarse']:+.4f})", flush=True)

# ---------------------------------------------------------------- P3 positive control (future pause length)
p_pc = oof(np.hstack([F_AT, plen[:, None]]), y, fold)
results["P3_with_true_pause_length_auroc"] = roc_auc_score(y, p_pc)
print(f"P3 positive control (adds TRUE pause length, a future quantity): AUROC {results['P3_with_true_pause_length_auroc']:.4f} (must be ~0.93+)", flush=True)

# ---------------------------------------------------------------- P4 stacking: parameter-free vs fitted level 2
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


from sklearn.linear_model import LogisticRegression

oof_m = dict(np.load(f"{CACHE}/oof_models.npz"))
Z = np.column_stack([logit(oof_m["acoustic_timing_gbm"]), logit(oof_m["text_official_punct"])])
mean_logit = 1 / (1 + np.exp(-Z.mean(1)))
stack = np.zeros(N)
for k in range(5):
    tr, te = fold != k, fold == k
    stack[te] = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
results["P4_mean_logit_auroc"] = roc_auc_score(y, mean_logit)
results["P4_fitted_stack_auroc"] = roc_auc_score(y, stack)
print(f"P4 acoustic+timing GBM with text LR: parameter-free mean logit AUROC {results['P4_mean_logit_auroc']:.4f} | "
      f"fitted stack AUROC {results['P4_fitted_stack_auroc']:.4f} (gap {results['P4_fitted_stack_auroc'] - results['P4_mean_logit_auroc']:+.4f})", flush=True)

# ---------------------------------------------------------------- P5 visibility: the rule, recomputed from the raw words (regression test in visibility_check.py)
import sys, subprocess
p5 = subprocess.run([sys.executable, "visibility_check.py"], capture_output=True, text=True)
results["P5_visibility_check_exit_code"] = p5.returncode
print("P5 " + p5.stdout.strip().splitlines()[-1], flush=True)

np.savez(f"{CACHE}/causality_checks.npz", p_shuffled=p_sh, p_fine=p_f, p_coarse=p_fc, p_pc=p_pc)
import json
json.dump({k: float(v) for k, v in results.items()}, open(f"{CACHE}/causality_checks.json", "w"), indent=1)
print("saved causality_checks.json")
