#!/usr/bin/env python3
"""
Exact paired dialogue-level bootstrap (N_BOOT=2000, seed=0) for:
  silence timer (LiveKit grid) - LiveKit v1 (text, hosted)
using the exact common 6,002-pause set and scoring functions from lab/eval_audit/step12.py.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lab/eval_audit"))

import fastscore as F
import official as O
import protocol as P
from common import LANGS

SP = 0.2
N_BOOT = 2000

items, keys, _ = P.get_folds()
item_index = {(it["conv"], it["i"]): j for j, it in enumerate(items)}

PUB_SCORE = {
    "SmartTurn v3.2 (audio, 8M)": "smart_turn_audio_adapter__cb4f57229a",
    "LiveKit v1-mini (text)": "live_kit_turn_detector_mini_adapter__7cd280604d",
    "LiveKit v1 (text, hosted)": "live_kit_turn_detector_adapter__turn_detector_v1",
    "ultraVAD": "ultra_vad_adapter__920c72c9d9",
}


def load_pred(md):
    return pd.concat([pd.read_parquet(f"{P.PRED}/{md}/{l}/predictions.parquet") for l in LANGS], ignore_index=True)


sc_pub = {n: O.scored_table(load_pred(md), SP) for n, md in PUB_SCORE.items()}
common = set(item_index)
for sc in sc_pub.values():
    common &= set(zip(sc["id"], sc["span_index"]))
common = sorted(common)
base = pd.DataFrame(common, columns=["id", "span_index"])
COLS = ["label", "span_dur", "p_eot", "score_time", "score_point_s"]


def align(sc):
    m = base.merge(sc[["id", "span_index"] + COLS], on=["id", "span_index"], how="left", validate="one_to_one")
    assert m[COLS].notna().all().all()
    return m


det_sc = align(sc_pub["LiveKit v1 (text, hosted)"])
EOT = det_sc["label"].eq("eot").to_numpy()
DUR = det_sc["span_dur"].to_numpy(dtype=float)
P_DET = det_sc["p_eot"].to_numpy(dtype=float)
item_ids = [item_index[(i, s)] for i, s in zip(det_sc["id"], det_sc["span_index"])]
GROUP = np.asarray([keys[j] for j in item_ids])

# Point estimates
pt_timer = O.vad_headline(det_sc)
pt_det = O.headline(det_sc)

# Shared dialogue-level bootstrap (exact same seed=0 and G_ALL order as step12.py)
rng = np.random.default_rng(0)
G_ALL = sorted(set(GROUP))
mem = [np.flatnonzero(GROUP == g) for g in G_ALL]
picks = rng.integers(0, len(G_ALL), size=(N_BOOT, len(G_ALL)))

diffs_5, diffs_10 = [], []
for b in range(N_BOOT):
    idx = np.concatenate([mem[g] for g in picks[b]])
    e = EOT[idx]
    if e.all() or (~e).all():
        continue
    ht = O.vad_headline(det_sc.iloc[idx])
    hd = F.headline(e, DUR[idx], P_DET[idx], with_cls=False)
    diffs_5.append(1000.0 * (float(ht["lat_5"]) - float(hd["lat_5"])))
    diffs_10.append(1000.0 * (float(ht["lat_10"]) - float(hd["lat_10"])))

diffs_5 = np.array(diffs_5)
diffs_10 = np.array(diffs_10)

out = {
    "n_spans": len(common),
    "n_dialogues": len(G_ALL),
    "n_boot": len(diffs_5),
    "lat_5_ms": {
        "timer_point": round(1000.0 * float(pt_timer["lat_5"]), 2),
        "detector_point": round(1000.0 * float(pt_det["lat_5"]), 2),
        "diff_point": round(1000.0 * (float(pt_timer["lat_5"]) - float(pt_det["lat_5"])), 2),
        "paired_ci95_lo": round(float(np.percentile(diffs_5, 2.5)), 2),
        "paired_ci95_hi": round(float(np.percentile(diffs_5, 97.5)), 2),
    },
    "lat_10_ms": {
        "timer_point": round(1000.0 * float(pt_timer["lat_10"]), 2),
        "detector_point": round(1000.0 * float(pt_det["lat_10"]), 2),
        "diff_point": round(1000.0 * (float(pt_timer["lat_10"]) - float(pt_det["lat_10"])), 2),
        "paired_ci95_lo": round(float(np.percentile(diffs_10, 2.5)), 2),
        "paired_ci95_hi": round(float(np.percentile(diffs_10, 97.5)), 2),
    },
}

out_path = os.path.join(ROOT, "week-6/paired_gap_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
