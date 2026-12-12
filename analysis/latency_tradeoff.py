"""
latency_tradeoff.py - the evaluation the proposal actually promised: turn-taking latency vs false-interruption
rate (FIR), model+timer hybrid vs a silence timer alone, on the engine val split.

Silence timer T (Silero-style):   a HOLD pause >= T is a false interruption; every EOT is answered after T.
Model + fallback timer (theta, T): at pause onset the model commits EOT if P(EOT) >= theta (latency ~ one 20 ms frame),
                                   otherwise the timer takes over. FIR = P(p>=theta or len>=T | HOLD);
                                   EOT latency = 0.02 s if p>=theta else T.
Both scorers see the same pauses, so (median latency, FIR) pairs are directly comparable and the
'5% FIR' operating point of the proposal can be read off. Also reports the frame-level view: for an EOT pause
the human answer would come after the pause anyway, so 'latency saved' = T - 0.02 for every EOT the model catches.
"""
import json
import os

import numpy as np
import pandas as pd

from common import CACHE, RESULTS, bootstrap_auroc_ci, load_cache, md_table

win, items = load_cache()
N = len(items)
y = np.array([it["is_eot"] for it in items])
plen = np.array([it["pause_len"] for it in items])
convs = np.array([it["conv"] for it in items])
val_idx = np.load(f"{CACHE}/engine_val_idx.npy")
FRAME = 0.02

scorers = {}
B = np.load(f"{CACHE}/baseline_probs_proper.npz")
for k in ["B3_lr_causal_meta", "B4_lr_causal_acoustic", "B5_gbm_causal_meta_acoustic"]:
    scorers[k] = B[k]
if os.path.exists(f"{CACHE}/probs.npz"):
    P = np.load(f"{CACHE}/probs.npz")
    meta = json.load(open(f"{CACHE}/probs_meta.json"))
    # best checkpoint per sweep by val AUROC
    from common import auroc
    best = {}
    for key in meta:
        p = P[f"{key}/eot"]
        a = auroc(y[val_idx], p[val_idx])
        sw = meta[key]["sweep"]
        if sw not in best or a > best[sw][1]:
            best[sw] = (key, a)
    for sw, (key, a) in best.items():
        scorers[f"ckpt {key} (val AUROC {a:.3f})"] = P[f"{key}/eot"]

idx = val_idx
yv, lv = y[idx], plen[idx]
hold, eot = yv == 0, yv == 1

lines = ["# Latency vs false-interruption tradeoff (engine val split, n=%d, HOLD=%d, EOT=%d)\n" % (len(idx), hold.sum(), eot.sum())]
lines.append("## Silence timer alone")
rows = []
for T in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]:
    rows.append(dict(timer_s=T, FIR=float((lv[hold] >= T).mean()), median_latency_s=T,
                     eot_pauses_shorter_than_timer=float((lv[eot] < T).mean())))
lines.append(md_table(pd.DataFrame(rows), floatfmt=".3f"))
lines.append("(FIR = share of HOLD pauses at least as long as the timer, i.e. the agent would barge in; "
             "'eot_pauses_shorter_than_timer' = EOT clips whose trailing silence ends before the timer fires, where the benchmark cannot observe the timer.)\n")

lines.append("## Model + fallback timer: operating points")
rows = []
for name, p in scorers.items():
    pv = p[idx]
    for T in [0.8, 0.5]:
        for theta in [0.3, 0.5, 0.7, 0.8, 0.9]:
            commit = pv >= theta
            fir = float((commit[hold] | (lv[hold] >= T)).mean())
            lat = np.where(commit[eot], FRAME, T)
            rows.append(dict(scorer=name, timer_s=T, theta=theta, FIR=fir, timer_only_FIR=float((lv[hold] >= T).mean()),
                             eot_caught=float(commit[eot].mean()), median_latency_s=float(np.median(lat)),
                             mean_latency_s=float(lat.mean())))
df = pd.DataFrame(rows)
lines.append(md_table(df, floatfmt=".3f"))
lines.append("")
lines.append("## Best achievable at the proposal's 5% FIR line (timer 0.8 s), per scorer")
rows = []
for name, p in scorers.items():
    pv = p[idx]
    T = 0.8
    base_fir = float((lv[hold] >= T).mean())
    best = None
    for theta in np.round(np.arange(0.05, 1.0, 0.01), 2):
        commit = pv >= theta
        fir = float((commit[hold] | (lv[hold] >= T)).mean())
        if fir <= 0.05:
            lat = np.where(commit[eot], FRAME, T)
            cand = dict(scorer=name, theta=float(theta), FIR=fir, eot_caught=float(commit[eot].mean()),
                        median_latency_s=float(np.median(lat)), mean_latency_s=float(lat.mean()))
            if best is None or cand["mean_latency_s"] < best["mean_latency_s"]:
                best = cand
    rows.append(best or dict(scorer=name, theta=None, FIR=None, eot_caught=None, median_latency_s=None, mean_latency_s=None))
lines.append(f"Timer-only FIR at 0.8 s = {base_fir:.3f}; the model can only add false interruptions on top of that, so FIR <= 5% is "
             f"{'impossible with this timer on this data' if base_fir > 0.05 else 'feasible'}.")
lines.append(md_table(pd.DataFrame(rows), floatfmt=".3f"))
lines.append("")
lines.append("## Iso-FIR comparison: best hybrid (any fallback timer, any theta) vs best timer alone at the same FIR budget")
rows = []
for target in [0.05, 0.08, 0.11, 0.15]:
    timer_only = None
    for T in np.round(np.arange(0.2, 2.01, 0.05), 2):
        if float((lv[hold] >= T).mean()) <= target:
            timer_only = float(T)
            break
    rows.append(dict(FIR_budget=target, scorer="timer only", fallback_s=timer_only, theta=None,
                     FIR=float((lv[hold] >= timer_only).mean()) if timer_only else None,
                     eot_caught=0.0, mean_latency_s=timer_only, median_latency_s=timer_only))
    for name, p in scorers.items():
        pv = p[idx]
        best = None
        for T in np.round(np.arange(0.5, 2.01, 0.05), 2):
            if float((lv[hold] >= T).mean()) > target:
                continue
            for theta in np.round(np.arange(0.05, 1.0, 0.01), 2):
                commit = pv >= theta
                fir = float((commit[hold] | (lv[hold] >= T)).mean())
                if fir > target:
                    continue
                lat = np.where(commit[eot], FRAME, T)
                cand = dict(FIR_budget=target, scorer=name, fallback_s=float(T), theta=float(theta), FIR=fir,
                            eot_caught=float(commit[eot].mean()), mean_latency_s=float(lat.mean()),
                            median_latency_s=float(np.median(lat)))
                if best is None or cand["mean_latency_s"] < best["mean_latency_s"]:
                    best = cand
        rows.append(best or dict(FIR_budget=target, scorer=name, fallback_s=None, theta=None, FIR=None,
                                 eot_caught=None, mean_latency_s=None, median_latency_s=None))
lines.append(md_table(pd.DataFrame(rows), floatfmt=".3f"))
lines.append("(The hybrid's mean latency must be lower than 'timer only' at the same FIR budget for the model to be worth deploying.)\n")

lines.append("## Timer with model-driven EXTENSION: base timer 0.8 s; if P(EOT) < theta_lo at onset, wait 1.5 s instead "
             "(optionally commit at onset if P(EOT) >= theta_hi)")
lines.append("Where the plain timer fails is barging in on long HOLD pauses. A model that merely recognises a HOLD at onset can "
             "lengthen the timer for that pause. 'timer_only_latency_at_same_FIR' is the plain timer that reaches the same FIR; "
             "'gain_s' = that latency minus the hybrid's mean latency (positive = the model helps).\n")


def timer_latency_at_fir(target):
    for T in np.round(np.arange(0.2, 3.01, 0.05), 2):
        if float((lv[hold] >= T).mean()) <= target:
            return float(T)
    return float("nan")


T0, TL = 0.8, 1.5
rows = []
for name, p in scorers.items():
    pv = p[idx]
    for theta_hi in [None, 0.5, 0.55]:
        for theta_lo in np.round(np.arange(0.20, 0.61, 0.05), 2):
            ext = pv < theta_lo
            commit = (pv >= theta_hi) if theta_hi is not None else np.zeros_like(ext)
            eff_T = np.where(ext, TL, T0)
            fir = float((commit[hold] | (lv[hold] >= eff_T[hold])).mean())
            lat = np.where(commit[eot], FRAME, eff_T[eot])
            tl = timer_latency_at_fir(fir)
            rows.append(dict(scorer=name, theta_hi=theta_hi, theta_lo=float(theta_lo), FIR=fir, extended_share=float(ext.mean()),
                             eot_caught=float(commit[eot].mean()), mean_latency_s=float(lat.mean()),
                             timer_only_latency_at_same_FIR=tl, gain_s=tl - float(lat.mean())))
ext_df = pd.DataFrame(rows)
best_rows = ext_df.sort_values("gain_s", ascending=False).groupby("scorer").head(3).sort_values(["scorer", "gain_s"], ascending=[True, False])
lines.append("Top 3 operating points per scorer by latency gain over the plain timer at equal FIR:")
lines.append(md_table(best_rows, floatfmt=".3f"))
lines.append("")

lines.append("## Reading guide")
lines.append("- A scorer helps only if it catches a large share of EOT pauses at onset while adding few false interruptions on HOLD pauses.")
lines.append("- Mean latency = 0.02*caught + T*(1-caught); the proposal's <300 ms target with T=0.8 needs eot_caught > 64% at FIR <= 5%.")
with open(f"{RESULTS}/latency_tradeoff.md", "w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
