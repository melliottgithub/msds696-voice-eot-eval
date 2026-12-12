"""
common.py - shared helpers for the 2026-10-26 evaluation audit of the VAP/EOT checkpoints.

Read-only with respect to src/, data/ and checkpoints/. Reproduces the exact item ordering of
src/dataset.py (languages en,es,fr,de,it,pt; parquet row order; spans in order; rows without spans
skipped) so the 12h engine's random_split(seed=42) can be reconstructed without decoding audio.
"""
import io
import json
import os
import sys
import wave

import duckdb
import numpy as np
import torch
from torch.utils.data import random_split

ROOT = "/home/mellio/workspace/projects/msds696-practicum2"
DATA = f"{ROOT}/data/eot-bench"
LAB = f"{ROOT}/lab/eval_audit"
CACHE = f"{LAB}/cache"
RESULTS = f"{LAB}/results"
LANGS = ["en", "es", "fr", "de", "it", "pt"]
SR = 16000
MAX_CTX_SEC = 6.0
MAX_CTX = int(MAX_CTX_SEC * SR)

sys.path.insert(0, f"{ROOT}/src")
from model import VoiceActivityProjectionModel  # noqa: E402
from loss import AsymmetricTurnTakingLoss  # noqa: E402

os.makedirs(CACHE, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)


# ----------------------------------------------------------------------------- items / labels
def build_items():
    """Same loop as TurnTakingPauseDataset.__init__ but metadata only. Index == dataset index."""
    con = duckdb.connect()
    items = []
    for lang in LANGS:
        rows = con.execute(
            f'SELECT id, duration, silence_spans, words FROM "{DATA}/{lang}_validation.parquet"'
        ).fetchall()
        for row_i, (rid, dur, spans, words) in enumerate(rows):
            if not spans or len(spans) == 0:
                continue
            n = len(spans)
            prev_end, prev_len = 0.0, 0.0
            parts = rid.split("__")
            dialog = parts[1] if len(parts) >= 3 else rid
            for i, s in enumerate(spans):
                st, en = float(s["start"]), float(s["end"])
                pl = en - st
                is_eot = 1 if (i == n - 1 or en >= dur - 0.1) else 0
                vap = [
                    float((not is_eot) and pl < 0.20),
                    float((not is_eot) and pl < 0.60),
                    float((not is_eot) and pl < 1.20),
                    float((not is_eot) and pl < 2.00),
                ]
                # transcript lag: decision at s + 0.2 s, benchmark lag 0.5 s, so only words ending by s - 0.3 are visible
                w_before = [w for w in (words or []) if float(w["end"]) <= st - 0.3 + 1e-6]
                items.append(dict(
                    gidx=len(items), conv=rid, dialog=dialog, lang=lang, row=row_i, i=i, n=n,
                    start=st, end=en, dur=dur, pause_len=pl, is_eot=is_eot, vap=vap,
                    speech_run=st - prev_end, prev_pause_len=prev_len,
                    words_before=len(w_before),
                    gap_since_last_word=(st - float(w_before[-1]["end"])) if w_before else st,
                ))
                prev_end, prev_len = en, pl
    return items


def engine_split(n_items, seed=42):
    """The 12h engine's split: random_split(full_ds, [n-val, val], generator seed 42)."""
    val_size = max(1, int(0.2 * n_items))
    train_size = n_items - val_size
    tr, va = random_split(list(range(n_items)), [train_size, val_size],
                          generator=torch.Generator().manual_seed(seed))
    return np.array(sorted(tr.indices)), np.array(sorted(va.indices))


# ----------------------------------------------------------------------------- audio cache
def decode_rows(lang):
    con = duckdb.connect()
    rows = con.execute(
        f'SELECT id, audio, duration, silence_spans FROM "{DATA}/{lang}_validation.parquet"'
    ).fetchall()
    for rid, audio_dict, dur, spans in rows:
        if not spans or len(spans) == 0:
            continue
        with io.BytesIO(audio_dict["bytes"]) as bio:
            with wave.open(bio, "rb") as w:
                assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, \
                    (rid, w.getframerate(), w.getnchannels(), w.getsampwidth())
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        yield rid, raw, dur, spans


def window_for(raw, start_sec, ctx_samples=MAX_CTX):
    """Causal window ending at pause start, left zero-padded: identical to dataset.py semantics."""
    ps = int(start_sec * SR)
    if ps >= ctx_samples:
        return raw[ps - ctx_samples:ps]
    pad = np.zeros(ctx_samples - ps, dtype=np.int16)
    return np.concatenate([pad, raw[:ps]])


def load_cache():
    win = np.load(f"{CACHE}/windows_6s_int16.npy", mmap_mode="r")
    with open(f"{CACHE}/items.json") as f:
        items = json.load(f)
    return win, items


def slice_ctx(win_batch_int16, context_sec, device):
    """int16 [B, MAX_CTX] -> float32 [B, ctx] on device, same scaling as dataset.py (/32768)."""
    ctx = int(context_sec * SR)
    x = torch.from_numpy(np.ascontiguousarray(win_batch_int16[:, MAX_CTX - ctx:])).to(device)
    return x.float() / 32768.0


# ----------------------------------------------------------------------------- checkpoints
SWEEPS = [
    # (sweep key, checkpoint dir, report path)
    ("t4", f"{ROOT}/checkpoints", f"{ROOT}/checkpoints/experiment_report.jsonl"),
    ("l4", f"{ROOT}/checkpoints/l4_context_scaling", f"{ROOT}/checkpoints/l4_context_scaling/experiment_report.jsonl"),
    ("a100", f"{ROOT}/checkpoints/a100_deep_foundation", f"{ROOT}/checkpoints/a100_deep_foundation/experiment_report.jsonl"),
]


def registry():
    """Every trained checkpoint with its config (from the sweep report) and reported metrics."""
    out = []
    for sweep, d, rep in SWEEPS:
        for line in open(rep):
            if not line.strip():
                continue
            r = json.loads(line)
            path = f"{d}/best_trial_{r['trial']}.pt"
            if not os.path.exists(path):
                continue
            out.append(dict(key=f"{sweep}/{r['trial']}", sweep=sweep, trial=r["trial"], path=path,
                            config=r["config"], reported=dict(best_loss=r["best_loss"], **(r["metrics"] or {}))))
    return out


def arch_from_state_dict(sd):
    d = sd["input_proj.weight"].shape[0]
    layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("transformer_encoder.layers."))
    ff = sd["transformer_encoder.layers.0.linear1.weight"].shape[0]
    nhead = 8 if d >= 512 else 4  # twelve_hour_engine.py rule; nhead is not recoverable from shapes
    return dict(d_model=d, num_layers=layers, dim_feedforward=ff, nhead=nhead,
                params=int(sum(v.numel() for v in sd.values())))


def load_model(path, device):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    arch = arch_from_state_dict(sd)
    m = VoiceActivityProjectionModel(d_model=arch["d_model"], nhead=arch["nhead"],
                                     num_layers=arch["num_layers"], dim_feedforward=arch["dim_feedforward"])
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), arch


# ----------------------------------------------------------------------------- tables
def md_table(df, floatfmt=".4f", index=False):
    """Minimal DataFrame -> GitHub markdown (the venv has no tabulate)."""
    import pandas as pd
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if np.isnan(v) else format(float(v), floatfmt)
        if isinstance(v, (bool, np.bool_)):
            return str(bool(v))
        return str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(r[c]) for c in df.columns) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- metrics
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def average_precision(y, s):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def ece(y, p, n_bins=10):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def classification_summary(y, p):
    """y: 1=EOT, 0=HOLD. p: P(EOT). Returns dict of the metrics the audit asked for."""
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    out = dict(n=int(len(y)), pos_rate=float(y.mean()))
    out["auroc"] = auroc(y, p)
    out["ap"] = average_precision(y, p)
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = ece(y, p)
    out["mean_p"] = float(p.mean())
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    best_f1, best_f1_t, best_acc, best_acc_t = -1, None, -1, None
    sweep = {}
    holds = y == 0; eots = y == 1
    for t in ths:
        pred = p >= t
        tp = int((pred & eots).sum()); fp = int((pred & holds).sum()); fn = int((~pred & eots).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        acc = float((pred == eots).mean())
        fc = float(fp / max(1, holds.sum()))            # false cutoff: HOLD predicted as EOT
        miss = float(fn / max(1, eots.sum()))           # missed EOT: EOT predicted as HOLD
        sweep[float(t)] = dict(acc=acc, f1=f1, fc_rate=fc, missed_eot=miss, pred_eot_rate=float(pred.mean()))
        if f1 > best_f1:
            best_f1, best_f1_t = f1, float(t)
        if acc > best_acc:
            best_acc, best_acc_t = acc, float(t)
    out.update(acc_05=sweep[0.5]["acc"], f1_05=sweep[0.5]["f1"], fc_05=sweep[0.5]["fc_rate"],
               missed_05=sweep[0.5]["missed_eot"], pred_eot_05=sweep[0.5]["pred_eot_rate"],
               best_f1=best_f1, best_f1_t=best_f1_t, best_acc=best_acc, best_acc_t=best_acc_t,
               sweep=sweep)
    return out


def bootstrap_auroc_ci(y, p, groups, n_boot=1000, seed=0):
    """Conversation-level bootstrap CI for AUROC (resample groups, not items)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(auroc(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
