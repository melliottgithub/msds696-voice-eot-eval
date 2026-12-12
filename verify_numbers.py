#!/usr/bin/env python3
"""
One-command verification of every number presented in the MSDS 696 Final Presentation
and README against the locked JSON outputs in results/.

Run: python3 verify_numbers.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
d = json.loads((ROOT / "results" / "step12_results.json").read_text())
p = json.loads((ROOT / "results" / "paired_gap_results.json").read_text())

TIMER = "silence timer (LiveKit grid)"
DET = "LiveKit v1 (text, hosted)"
AUDIO = "acoustic + timing GBM"
FUSION = "feature-level fusion GBM (acoustic + timing + text)"
TRANS = "audio transformer (mid_c20_asym, 3-seed mean)"
LANGS = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese"}

def ms(row, key="lat_5"):
    return 1000 * d["rows"][row]["point"][key]

timer, det, audio, fusion = ms(TIMER), ms(DET), ms(AUDIO), ms(FUSION)
gain = timer - det
own = timer - audio
fus_gain = timer - fusion
p5 = (round(p["lat_5_ms"]["paired_ci95_lo"]), round(p["lat_5_ms"]["paired_ci95_hi"]))
p10 = (round(p["lat_10_ms"]["paired_ci95_lo"]), round(p["lat_10_ms"]["paired_ci95_hi"]), round(p["lat_10_ms"]["diff_point"]))
lg = {l: 1000 * (d["per_language"][TIMER][l]["lat_5"] - d["per_language"][DET][l]["lat_5"]) for l in LANGS}
auc_tr, auc_gbm = d["rows"][TRANS]["point"]["auc"], d["rows"][AUDIO]["point"]["auc"]
lo_l, hi_l = min(lg, key=lg.get), max(lg, key=lg.get)

assert (d["common_spans"], d["common_turns"], p["n_dialogues"], p["n_boot"]) == (6002, 2400, 478, 2000)
assert (round(timer), round(det), round(audio), round(fusion), round(gain), round(own), round(fus_gain)) == (1100, 738, 1014, 949, 362, 86, 151)
assert p5 == (302, 487) and p10 == (361, 511, 462) and min(lg.values()) > 0
assert (f"{auc_tr:.3f}", f"{auc_gbm:.3f}") == ("0.735", "0.773")
assert (round(lg[lo_l] / 10) * 10, round(lg[hi_l] / 10) * 10, LANGS[lo_l], LANGS[hi_l]) == (300, 1060, "Portuguese", "English")

print("ALL PRESENTATION NUMBERS VERIFIED AGAINST LOCKED JSON OUTPUTS:")
print(f"  Sample: {d['common_spans']} pauses | {d['common_turns']} turns | {p['n_dialogues']} dialogues | 6 languages")
print(f"  Wait at 5% false cutoffs:")
print(f"    Silence timer (baseline):       {timer:6.1f} ms")
print(f"    Own Audio+Timing GBM:           {audio:6.1f} ms  ({own:+.1f} ms saved, AUC {auc_gbm:.3f})")
print(f"    Own 4-Layer Audio Transformer:  AUC {auc_tr:.3f}")
print(f"    Own Audio+Timing+Words Fusion:  {fusion:6.1f} ms  ({fus_gain:+.1f} ms saved)")
print(f"    LiveKit v1 (word-based):        {det:6.1f} ms  ({gain:+.1f} ms saved)")
print(f"  Paired dialogue bootstrap (2,000 draws of 478 dialogues):")
print(f"    5% cutoffs:  +{gain:.0f} ms (95% CI: {p5[0]} to {p5[1]} ms)")
print(f"    10% cutoffs: +{p10[2]} ms (95% CI: {p10[0]} to {p10[1]} ms)")
print(f"  Per-language gain (all 6 positive): {LANGS[lo_l]} (~{round(lg[lo_l]/10)*10} ms) to {LANGS[hi_l]} (~{round(lg[hi_l]/10)*10} ms)")
