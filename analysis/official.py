"""
official.py - thin wrapper around the vendored OFFICIAL eot-bench scoring code (third_party/eot_bench_official/metrics.py).

Headline numbers follow eot_harness/comparison.py: false-cutoff rate at a 0.3 s / 0.6 s mean-latency budget
(get_pareto_operating_points on 'mean_latency'), and mean latency at a 5 % / 10 % false-cutoff budget
(get_pareto_operating_points on 'cutoff_rate'), from the joint policy sweep over (threshold, action_delay, timeout)
with hold spans filtered to 0.2-5.0 s and EOT spans all kept. AUC / AP are the harness' diagnostics.

Dialogue bootstrap: scored spans are resampled by dialogue group and the same sweep is re-run on each resample.
"""
import importlib.util
import math
import os

import numpy as np
import pandas as pd

from common import LAB

_PATH = f"{LAB}/third_party/eot_bench_official/metrics.py"
_spec = importlib.util.spec_from_file_location("eot_bench_official_metrics", _PATH)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

LATENCY_BUDGETS = (0.3, 0.6)
CUTOFF_BUDGETS = (0.05, 0.10)
KEYS = ["fc_300", "fc_600", "lat_5", "lat_10"]


def scored_table(pred_df, score_point=0.2):
    """One official score per span (first prediction at silence_dur >= score_point); max-score mode if None."""
    if score_point is None:
        return M.max_score_table(pred_df)
    return M.official_score_table(pred_df, score_point_s=score_point)


def _ops(sweep):
    model = sweep[sweep["policy_type"] == "model"]
    a = M.get_pareto_operating_points(model, "mean_latency", list(LATENCY_BUDGETS))
    b = M.get_pareto_operating_points(model, "cutoff_rate", list(CUTOFF_BUDGETS))
    out = {}
    for budget, row in zip(LATENCY_BUDGETS, a.itertuples()):
        out[f"fc_{int(round(budget * 1000))}"] = float(row.value) if row.feasible else math.nan
    for budget, row in zip(CUTOFF_BUDGETS, b.itertuples()):
        out[f"lat_{int(round(budget * 100))}"] = float(row.value) if row.feasible else math.nan
    return out


def headline_from_predictions(pred_df, score_point):
    """Full official path (handles streaming adapters that have no score point -> 'max' mode)."""
    tradeoff, summary = M.compute_metrics_from_predictions(pred_df, score_point_s=score_point)
    out = _ops(tradeoff)
    out["auc"], out["ap"] = float(summary["auc"]), float(summary["ap"])
    out["n_hold"], out["n_eot"] = int(summary["n_scored_hold_spans"]), int(summary["n_scored_eot_spans"])
    return out, summary


def headline(scored, prediction_rows=None):
    """Official headline numbers for one scored span table (all languages pooled or one language)."""
    sweep = M.compute_joint_policy_sweep(scored, include_vad_baseline=False, prediction_rows=prediction_rows)
    out = _ops(sweep)
    cls = M.compute_classification_metrics(scored)
    out["auc"] = float(cls.get("auc", math.nan))
    out["ap"] = float(cls.get("ap", math.nan))
    out["n_hold"] = int((scored["label"] == "hold").sum())
    out["n_eot"] = int((scored["label"] == "eot").sum())
    return out


def vad_headline(scored):
    """Silence-timer-only baseline on the same spans, on LiveKit's VAD grid (comparison.py: 0.01 s steps from 0.2 s to
    5.0 s, plus the 0.3 s and 0.6 s budget points). AUC/AP are not defined for a timer and are returned as NaN."""
    delays = np.round(np.arange(0.2, 5.0 + 0.005, 0.01), 6)
    delays = np.unique(np.concatenate([delays, [0.3, 0.6]]))
    delays = delays[(delays >= 0.2 - 1e-9) & (delays <= 5.0 + 1e-9)]
    rows = pd.DataFrame(M._vad_baseline_rows_from_scored_spans(scored, delay_arr=delays))
    out = {}
    for b in LATENCY_BUDGETS:
        ok = rows[rows["mean_latency"] <= b + 1e-9]
        out[f"fc_{int(round(b * 1000))}"] = float(ok["cutoff_rate"].min()) if len(ok) else math.nan
    for b in CUTOFF_BUDGETS:
        ok = rows[rows["cutoff_rate"] <= b + 1e-9]
        out[f"lat_{int(round(b * 100))}"] = float(ok["mean_latency"].min()) if len(ok) else math.nan
    out.update(auc=math.nan, ap=math.nan, n_hold=int((scored["label"] == "hold").sum()),
               n_eot=int((scored["label"] == "eot").sum()))
    return out


def bootstrap(scored, groups, n_boot=200, seed=0, with_vad=False):
    """Dialogue-level bootstrap of the headline numbers. `groups`: array aligned with scored rows."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        sub = scored.iloc[idx]
        if (sub["label"] == "eot").sum() == 0 or (sub["label"] == "hold").sum() == 0:
            continue
        reps.append(vad_headline(sub) if with_vad else headline(sub))
    return pd.DataFrame(reps)


def ci(frame, key, lo=2.5, hi=97.5):
    v = frame[key].to_numpy(dtype=float)
    v = v[~np.isnan(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if len(v) else (math.nan, math.nan)


def fmt_row(h, c=None):
    """'9.9% [7.7,13.8]' style cells; ms for latencies."""
    def pct(k):
        s = f"{100 * h[k]:.1f}%"
        return s + (f" [{100 * c[k][0]:.1f},{100 * c[k][1]:.1f}]" if c else "")

    def ms(k):
        s = f"{1000 * h[k]:.0f}"
        return s + (f" [{1000 * c[k][0]:.0f},{1000 * c[k][1]:.0f}]" if c else "")
    return pct("fc_300"), pct("fc_600"), ms("lat_5"), ms("lat_10")
