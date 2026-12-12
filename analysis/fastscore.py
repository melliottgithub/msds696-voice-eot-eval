"""
fastscore.py - vectorized equivalent of the official score-point headline metrics, used ONLY for bootstrap resampling
(the official sweep takes ~1.5 s per call; hundreds of resamples x many rows would take hours).
Point estimates in every report come from the official code (official.py); this module is validated against it in
`python fastscore.py` (exact agreement on the full tables and on random resamples) before any CI is trusted.

Policy algebra (score point s = 0.2 <= every action delay a <= timeout T):
  hold with score fired (p > thr):   cutoff iff dur > a            hold with no fire: cutoff iff dur > T
  EOT fired:                         latency a                      EOT not fired:     latency T (a miss)
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

THR = np.round(np.arange(0.0, 1.01, 0.01), 2)
DEL = np.round(np.arange(0.2, 1.01, 0.1), 2)
TMO = np.round(np.arange(1.0, 3.51, 0.5), 2)
EPS = 1e-9
VALID = (TMO[None, :] + EPS >= DEL[:, None])          # (9, 6): official skips timeout < action_delay


def headline(is_eot, dur, p, with_cls=True):
    is_eot = np.asarray(is_eot, dtype=bool)
    dur = np.asarray(dur, dtype=float)
    p = np.asarray(p, dtype=float)
    h, e = ~is_eot, is_eot
    ph, dh, pe = p[h], dur[h], p[e]
    n_h, n_e = int(h.sum()), int(e.sum())
    fire = (ph[None, :] > THR[:, None]).astype(np.float64)             # (101, n_h)
    gtA = (dh[None, :] > DEL[:, None] + EPS).astype(np.float64)        # (9, n_h)
    gtT = (dh[None, :] > TMO[:, None] + EPS).astype(np.float64)        # (6, n_h)
    A = fire @ gtA.T                                                   # (101, 9)
    B = (1.0 - fire) @ gtT.T                                           # (101, 6)
    cut = (A[:, :, None] + B[:, None, :]) / n_h                        # (101, 9, 6)
    det = (pe[None, :] > THR[:, None]).sum(1) / n_e                    # (101,)
    lat = DEL[None, :, None] * det[:, None, None] + TMO[None, None, :] * (1.0 - det[:, None, None])
    ok = np.broadcast_to(VALID[None], cut.shape)
    out = {}
    for L in (0.3, 0.6):
        m = ok & (lat <= L + EPS)
        out[f"fc_{int(round(L * 1000))}"] = float(cut[m].min()) if m.any() else np.nan
    for C in (0.05, 0.10):
        m = ok & (cut <= C + EPS)
        out[f"lat_{int(round(C * 100))}"] = float(lat[m].min()) if m.any() else np.nan
    if with_cls:
        y = is_eot.astype(int)
        out["auc"] = float(roc_auc_score(y, p))
        out["ap"] = float(average_precision_score(y, p))
    out["n_hold"], out["n_eot"] = n_h, n_e
    return out


def bootstrap(is_eot, dur, p_list, groups, n_boot=500, seed=0, with_cls=True):
    """Dialogue-level bootstrap on shared resamples. p_list: list of aligned prediction vectors. Returns list of DataFrames."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    is_eot, dur = np.asarray(is_eot), np.asarray(dur)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    reps = [[] for _ in p_list]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if is_eot[idx].all() or (~is_eot[idx]).all():
            continue
        for r, p in zip(reps, p_list):
            r.append(headline(is_eot[idx], dur[idx], np.asarray(p)[idx], with_cls))
    return [pd.DataFrame(r) for r in reps]


if __name__ == "__main__":
    import time
    import official as O
    import protocol as P
    items, keys, fold = P.get_folds()
    rng = np.random.default_rng(0)
    worst = 0.0
    tests = []
    for model in ["smart_turn_audio_adapter__cb4f57229a", "live_kit_turn_detector_mini_adapter__7cd280604d",
                  "live_kit_turn_detector_adapter__turn_detector_v1", "ultra_vad_adapter__920c72c9d9"]:
        sc, pred, sp = P.published_scored(model, items, keys)
        if sp is None:
            print(f"(skip {model}: streaming adapter without a score point -> official 'max' mode, point estimates only)")
            continue
        tests.append((model, sc))
    r = P.score(items, keys, rng.random(len(items)), "random")
    tests.append(("random", r["scored"]))
    for name, sc in tests:
        sc = sc.sort_values(["id", "span_index"]).reset_index(drop=True)
        t0 = time.time(); off = O.headline(sc); t_off = time.time() - t0
        t0 = time.time(); fast = headline(sc["label"].eq("eot").to_numpy(), sc["span_dur"].to_numpy(), sc["p_eot"].to_numpy()); t_fast = time.time() - t0
        d = max(abs(off[k] - fast[k]) for k in ["fc_300", "fc_600", "lat_5", "lat_10", "auc", "ap"])
        worst = max(worst, d)
        print(f"{name[:40]:40s} full table: max |official - fast| = {d:.2e}   (official {t_off:.2f}s, fast {t_fast * 1000:.0f} ms)  "
              f"fc300 {off['fc_300']:.4f} lat5 {off['lat_5']:.4f}")
        # 15 random dialogue resamples
        groups = sc["group"].to_numpy()
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        wr = 0.0
        for _ in range(15):
            idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
            sub = sc.iloc[idx]
            o = O.headline(sub)
            f = headline(sub["label"].eq("eot").to_numpy(), sub["span_dur"].to_numpy(), sub["p_eot"].to_numpy())
            wr = max(wr, max(abs(o[k] - f[k]) for k in ["fc_300", "fc_600", "lat_5", "lat_10", "auc", "ap"]))
        worst = max(worst, wr)
        print(f"{'':40s} 15 resamples: max |official - fast| = {wr:.2e}")
    print("WORST DISAGREEMENT:", f"{worst:.2e}", "-> OK" if worst < 1e-9 else "-> MISMATCH, do not use")
