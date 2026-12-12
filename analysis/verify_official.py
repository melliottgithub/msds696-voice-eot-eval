"""
verify_official.py - before trusting the vendored scorer on our models, reproduce LiveKit's PUBLISHED numbers from their
committed prediction artifacts (README table for English; metrics/summary.json for every language and model).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from common import LAB
import official as O

PRED = f"{LAB}/third_party/eot_published_predictions"
LANGS = ["en", "es", "fr", "de", "it", "pt"]
# README (en), columns: FC@300ms, FC@600ms, Latency@5%FC, Latency@10%FC
README_EN = {
    "live_kit_turn_detector_adapter__turn_detector_v1": (9.9, 4.5, 543, 295),
    "smart_turn_audio_adapter__cb4f57229a": (35.2, 14.8, 1051, 739),
    "deepgram_flux_streaming_adapter__flux_general_multi": (12.9, 9.9, 1151, 548),
}
README_VAD_EN = (55.6, 21.7, 1600, 1000)

bad = 0
rows = []
for model_dir in sorted(os.listdir(PRED)):
    for lang in LANGS:
        pp = f"{PRED}/{model_dir}/{lang}/predictions.parquet"
        sp = f"{PRED}/{model_dir}/{lang}/metrics__summary.json"
        if not os.path.exists(pp) or not os.path.exists(sp):
            continue
        pub = json.load(open(sp))
        df = pd.read_parquet(pp)
        score_point = pub["operating_points"]["5pct"]["score_point_s"] if pub["operating_points"].get("5pct") else None
        h, _ = O.headline_from_predictions(df, score_point)
        sc = O.scored_table(df, score_point) if score_point is not None else None
        # compare with the published operating points (latency at 5/10 % cutoff) and AUC
        p5 = pub["operating_points"]["5pct"]["mean_latency"] if pub["operating_points"].get("5pct") else np.nan
        p10 = pub["operating_points"]["10pct"]["mean_latency"] if pub["operating_points"].get("10pct") else np.nan
        d5, d10, dauc = abs(h["lat_5"] - p5), abs(h["lat_10"] - p10), abs(h["auc"] - pub["auc"])
        ok = (np.isnan(d5) or d5 < 1e-6) and (np.isnan(d10) or d10 < 1e-6) and dauc < 1e-9
        bad += (not ok)
        rows.append(dict(model=model_dir.split("__")[0][:28], lang=lang, score_point=score_point, fc300=h["fc_300"], fc600=h["fc_600"],
                         lat5=h["lat_5"], lat10=h["lat_10"], auc=h["auc"], ap=h["ap"], match_published=ok))
        if lang == "en" and model_dir in README_EN:
            exp = README_EN[model_dir]
            got = (100 * h["fc_300"], 100 * h["fc_600"], 1000 * h["lat_5"], 1000 * h["lat_10"])
            print(f"README en {model_dir.split('__')[0]:40s} expected {exp} got ({got[0]:.1f}, {got[1]:.1f}, {got[2]:.0f}, {got[3]:.0f})")
        if lang == "en" and model_dir.startswith("smart_turn") and sc is not None:
            v = O.vad_headline(sc)
            print(f"README en VAD baseline expected {README_VAD_EN} got ({100 * v['fc_300']:.1f}, {100 * v['fc_600']:.1f}, {1000 * v['lat_5']:.0f}, {1000 * v['lat_10']:.0f})")

df = pd.DataFrame(rows)
df.to_csv(f"{LAB}/results/published_baselines_recomputed.csv", index=False)
print(f"\n{len(df)} model x language runs recomputed; {bad} disagree with the committed metrics/summary.json (5%/10% latency, AUC)")
print(df[~df.match_published].to_string() if bad else "all match")
