"""
step12.py - steps 1 and 2 of the plan, scored by LiveKit's own code (vendored metrics.py, see fetch_official.py).

Two groups, kept apart on purpose:

  A. ONSET decision (score point 0.2 s): VAD timer, the four published adapters whose official protocol is a score at 0.2 s
     (SmartTurn, LiveKit v1, LiveKit v1-mini, ultraVAD), and our models. Everyone in group A decides at the same moment,
     on the same spans (the full 6,002-span harness set), with a dialogue-level bootstrap whose resamples are shared.

  B. STREAMING vendors (Deepgram Flux, AssemblyAI, Soniox, Gradium, OpenAI Realtime, VAP). Their official protocol lets
     them fire at any time during the pause, and their official AUC is a max over the whole pause. Max-over-pause AUC
     rewards long silences, and long silences are the cutting artifact, so these are reported under their own rule
     (false cutoffs and latency only) and are NOT placed next to group A.

Our rows are out-of-fold: every held-out dialogue was scored by a model trained on the other four folds of the same
benchmark. That is IN-DOMAIN training on eot-bench, which LiveKit publishes for evaluation only. Internal estimates,
NOT leaderboard numbers.

usage: python step12.py            (N_BOOT=2000 pooled, N_BOOT_LANG=500 per language, WORKERS=8)
       python step12.py --smoke    (20 / 10 resamples, plumbing check)
"""
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import fastscore as F
import official as O
import protocol as P
from common import CACHE, LANGS, RESULTS

SMOKE = "--smoke" in sys.argv[1:]
N_BOOT = 20 if SMOKE else int(os.environ.get("N_BOOT", 2000))
N_BOOT_LANG = 10 if SMOKE else int(os.environ.get("N_BOOT_LANG", 500))
WORKERS = int(os.environ.get("WORKERS", 8))
SP = 0.2
KEYS = ["fc_300", "fc_600", "lat_5", "lat_10", "auc", "ap"]
KIND = {"fc_300": "pct", "fc_600": "pct", "lat_5": "ms", "lat_10": "ms", "auc": "num", "ap": "num"}
VAD = "silence timer (LiveKit grid)"
PRIMARY_PUB = "SmartTurn v3.2 (audio, 8M)"

items, keys, fold = P.get_folds()
P.check_alignment(items)
N = len(items)
y_items = np.array([it["is_eot"] for it in items])
item_index = {(it["conv"], it["i"]): j for j, it in enumerate(items)}

PUB_SCORE = {  # official protocol: one score at the 0.2 s score point
    PRIMARY_PUB: "smart_turn_audio_adapter__cb4f57229a",
    "LiveKit v1-mini (text)": "live_kit_turn_detector_mini_adapter__7cd280604d",
    "LiveKit v1 (text, hosted)": "live_kit_turn_detector_adapter__turn_detector_v1",
    "ultraVAD": "ultra_vad_adapter__920c72c9d9",
}
PUB_STREAM = {  # official protocol: streaming, max over the pause
    "Deepgram Flux": "deepgram_flux_streaming_adapter__flux_general_multi",
    "AssemblyAI": "assemblyai_streaming_adapter__universal_streaming_multilingual",
    "Soniox": "soniox_streaming_adapter__stt_rt_preview",
    "Gradium": "gradium_streaming_adapter__default",
    "OpenAI Realtime semantic VAD": "openai_realtime2_adapter__gpt_realtime_2_semantic_vad_auto",
    "VAP silent-agent": "vap_adapter__d8cef83e57",
}


def load_pred(md):
    return pd.concat([pd.read_parquet(f"{P.PRED}/{md}/{l}/predictions.parquet") for l in LANGS], ignore_index=True)


sc_pub = {n: O.scored_table(load_pred(md), SP) for n, md in PUB_SCORE.items()}
pred_stream = {n: load_pred(md) for n, md in PUB_STREAM.items()}

common = set(item_index)
for sc in sc_pub.values():
    common &= set(zip(sc["id"], sc["span_index"]))
common = sorted(common)
base = pd.DataFrame(common, columns=["id", "span_index"])
N_TURNS = len({c for c, _ in common})
print(f"common span set: {len(common)} pauses from {N_TURNS} turns", flush=True)
for n, sc in sc_pub.items():
    print(f"  {n:28s} own official table: {len(sc)} spans", flush=True)

COLS = ["label", "span_dur", "p_eot", "score_time", "score_point_s"]


def align(sc):
    m = base.merge(sc[["id", "span_index"] + COLS], on=["id", "span_index"], how="left", validate="one_to_one")
    assert m[COLS].notna().all().all(), "a common span has no score"
    m["language"] = m["id"].str.split("__").str[0]
    return m


def ours(p_items):
    """Our per-item P(EOT) -> harness grid -> LiveKit's official score table at 0.2 s -> common span set."""
    return align(O.scored_table(P.to_predictions(items, p_items), SP))


ref = align(sc_pub[PRIMARY_PUB])
EOT = ref["label"].eq("eot").to_numpy()
DUR = ref["span_dur"].to_numpy(dtype=float)
item_ids = [item_index[(i, s)] for i, s in zip(ref["id"], ref["span_index"])]
assert np.array_equal(EOT, np.array([items[j]["is_eot"] == 1 for j in item_ids])), "labels disagree with items"
GROUP = np.asarray([keys[j] for j in item_ids])
for n, sc in sc_pub.items():
    a = align(sc)
    assert np.array_equal(a["label"].eq("eot").to_numpy(), EOT), f"{n}: labels differ"
    assert np.allclose(a["span_dur"].to_numpy(dtype=float), DUR), f"{n}: durations differ"

# ---------------------------------------------------------------- rows (group A only; streaming is reported in table B)
ROWS = {}


def add(name, kind, sc, note=""):
    ROWS[name] = dict(kind=kind, note=note, sc=sc, p=sc["p_eot"].to_numpy(dtype=float))


add(VAD, "baseline", ref, "no model; LiveKit's VAD grid")
for n in PUB_SCORE:
    add(n, "published", align(sc_pub[n]), "zero-shot: trained elsewhere; committed predictions at 0.2 s")

# audio transformers: primary config chosen on INNER validation only (test folds untouched)
cva = np.load(f"{CACHE}/cv_audio.npz")
meta = json.load(open(f"{CACHE}/cv_audio_meta.json"))
CFGS = sorted({k.split("/")[0] for k in meta})
seed_sets = {c: tuple(sorted(int(k.rsplit("seed", 1)[1]) for k in meta if k.startswith(c + "/"))) for c in CFGS}
assert len(set(seed_sets.values())) == 1, f"configs have different seed sets: {seed_sets}"
SEEDS = list(next(iter(seed_sets.values())))
inner = {c: float(np.mean([max(e["inner_val_auroc"] for e in fc) for s in SEEDS for fc in meta[f"{c}/seed{s}"]["curves"]]))
         for c in CFGS}
PRIMARY = max(inner, key=inner.get)
print("inner-validation AUROC per config:", {c: round(v, 4) for c, v in inner.items()}, "-> primary:", PRIMARY, flush=True)


def audio_p(c, seeds):
    p = np.mean([cva[f"{c}/seed{s}/p_sel"] for s in seeds], axis=0)
    assert not np.isnan(p).any(), (c, seeds)
    return p


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def mean_logit(cols):
    return sigmoid(np.column_stack([logit(c) for c in cols]).mean(1))


def stack(cols):
    Z = np.column_stack([logit(c) for c in cols])
    out = np.zeros(N)
    for k in range(5):
        tr, te = fold != k, fold == k
        out[te] = LogisticRegression(C=1.0, max_iter=1000).fit(Z[tr], y_items[tr]).predict_proba(Z[te])[:, 1]
    return out


A_NAME = f"audio transformer ({PRIMARY}, 3-seed mean)"
A3 = audio_p(PRIMARY, SEEDS)
add(A_NAME, "ours", ours(A3), "in-domain: trained on the other four folds")
add(f"audio transformer ({PRIMARY}, seed {SEEDS[0]} only)", "ours", ours(audio_p(PRIMARY, [SEEDS[0]])), "in-domain, one model")

oof = dict(np.load(f"{CACHE}/oof_models.npz"))
ACOUS = "acoustic GBM (430 causal stats)"
TIMING = "timing GBM (causal timing only)"
AT = "acoustic + timing GBM"
TXT = "text LR (official visibility, ASR punctuation)"
TXT_NP = "text LR (official visibility, punctuation stripped)"
FUSE = "feature-level fusion GBM (acoustic + timing + text)"
LF_AT = "late fusion, parameter-free: acoustic+timing GBM + text LR"
LF_ALL = "late fusion, parameter-free: audio transformer + acoustic+timing GBM + text LR"
LF_STACK = "late fusion, fitted stack: acoustic+timing GBM + text LR"
add(ACOUS, "ours", ours(oof["acoustic_gbm"]))
add(TIMING, "ours", ours(oof["timing_gbm"]))
add(AT, "ours", ours(oof["acoustic_timing_gbm"]))
add(TXT, "ours", ours(oof["text_official_punct"]), "uses ASR punctuation, which the offline ASR wrote with the whole utterance")
add(TXT_NP, "ours", ours(oof["text_official_nopunct"]))
# no zero-delay text row: it sees the last word, which the 0.5 s transcript lag rules out (AUDIT_REPORT corrections)
add(FUSE, "ours", ours(oof["featfusion_gbm"]))
G, T = oof["acoustic_timing_gbm"], oof["text_official_punct"]
add(LF_AT, "ours", ours(mean_logit([G, T])), "no fitted weights")
add(LF_ALL, "ours", ours(mean_logit([A3, G, T])), "no fitted weights")
add(LF_STACK, "ours", ours(stack([G, T])), "stack fitted on other folds; no gap vs parameter-free (causality_checks P4)")

probs = np.load(f"{CACHE}/probs.npz")
for key, nm in [("l4/19", "sweep checkpoint l4/19 (14.3M)"), ("t4/19", "sweep checkpoint t4/19 (0.44M)"),
                ("a100/4", "sweep checkpoint a100/4 (38M)")]:
    add(nm, "reference", ours(probs[f"{key}/eot"]), "trained on ~80 % of these very rows: NOT held out")

# ---------------------------------------------------------------- dialogue bootstrap (shared resamples, parallel)
GLOB = {}


def _work(task):
    name, scope = task
    mem, picks = GLOB["scopes"][scope]
    r = GLOB["rows"][name]
    out = []
    for b in range(picks.shape[0]):
        idx = np.concatenate([mem[g] for g in picks[b]])
        e = EOT[idx]
        if e.all() or (~e).all():
            continue
        if name == VAD:
            h = O.vad_headline(r["sc"].iloc[idx])
        else:
            h = F.headline(e, DUR[idx], r["p"][idx], with_cls=True)
        row = {k: float(h[k]) for k in KEYS}
        row["b"] = b
        out.append(row)
    return name, scope, pd.DataFrame(out)


rng = np.random.default_rng(0)
G_ALL = sorted(set(GROUP))
scopes = {"all": ([np.flatnonzero(GROUP == g) for g in G_ALL], rng.integers(0, len(G_ALL), size=(N_BOOT, len(G_ALL))))}
for li, l in enumerate(LANGS):
    gl = [g for g in G_ALL if g.startswith(l + ":")]
    scopes[l] = ([np.flatnonzero(GROUP == g) for g in gl],
                 np.random.default_rng(100 + li).integers(0, len(gl), size=(N_BOOT_LANG, len(gl))))
GLOB["rows"] = ROWS
GLOB["scopes"] = scopes
tasks = [(n, s) for n in ROWS for s in scopes]
print(f"bootstrap: {len(ROWS)} rows x {len(scopes)} scopes; {N_BOOT} pooled and {N_BOOT_LANG} per-language resamples; "
      f"{WORKERS} processes", flush=True)
BOOT = {}
with cf.ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("fork")) as ex:
    for name, scope, df in ex.map(_work, tasks):
        BOOT.setdefault(name, {})[scope] = df
print("bootstrap done", flush=True)


# ---------------------------------------------------------------- point estimates (official code, common span set)
def point(name, sc):
    return O.vad_headline(sc) if name == VAD else O.headline(sc)


POINT = {}
for n, r in ROWS.items():
    POINT[n] = {"all": point(n, r["sc"])}
    for l in LANGS:
        POINT[n][l] = point(n, r["sc"][r["sc"]["language"] == l])


def ci(name, scope, k):
    v = BOOT[name][scope][k].to_numpy(dtype=float)
    if np.isnan(v).all():
        return np.nan, np.nan
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def cell(name, scope, k):
    v = POINT[name][scope][k]
    if v is None or np.isnan(v):
        return "n/a"
    lo, hi = ci(name, scope, k)
    if KIND[k] == "pct":
        s, w = f"{100 * v:.1f}%", f" [{100 * lo:.1f}, {100 * hi:.1f}]"
    elif KIND[k] == "ms":
        s, w = f"{1000 * v:.0f}", f" [{1000 * lo:.0f}, {1000 * hi:.0f}]"
    else:
        s, w = f"{v:.3f}", f" [{lo:.3f}, {hi:.3f}]"
    return s + (w if not np.isnan(lo) else "")


def paired(a, b):
    m = BOOT[a]["all"].merge(BOOT[b]["all"], on="b", suffixes=("_a", "_b"))
    out = {}
    for k in KEYS:
        d = (m[f"{k}_a"] - m[f"{k}_b"]).to_numpy(dtype=float)
        d = d[~np.isnan(d)]
        if len(d) == 0:
            out[k] = None
            continue
        better = (d < 0) if k.startswith(("fc", "lat")) else (d > 0)
        out[k] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                      p_better=float(better.mean()))
    return out


# streaming vendors under their OWN rule (max over the pause); point estimates on their full span sets
STREAM_MAX = {n: O.headline_from_predictions(pred_stream[n], None)[0] for n in PUB_STREAM}

# ---------------------------------------------------------------- tables
L = []
L.append("# Steps 1 and 2: every row scored by LiveKit's own code\n")
L.append(f"Group A: common span set of {len(common)} pauses from {N_TURNS} turns (all six languages), decision at the 0.2 s score point "
         "for every row. Intervals: 95 % dialogue-level bootstrap "
         f"({N_BOOT} resamples pooled, {N_BOOT_LANG} per language), same resamples for every row, so differences are paired.\n")

L.append("## A. Onset decision (0.2 s score point), pooled, all six languages\n")
L.append("| model | kind | FC @ 300 ms | FC @ 600 ms | latency @ 5 % FC (ms) | latency @ 10 % FC (ms) | AUC | AP | note |")
L.append("|---|---|---|---|---|---|---|---|---|")
for n, r in ROWS.items():
    L.append(f"| {n} | {r['kind']} | " + " | ".join(cell(n, "all", k) for k in KEYS) + f" | {r['note']} |")

L.append("\n## B. Streaming vendors under their OWN official rule (max over the pause). Point estimates, no CI, not comparable to A.\n")
L.append("| model | FC @ 300 ms | FC @ 600 ms | latency @ 5 % FC (ms) | latency @ 10 % FC (ms) |")
L.append("|---|---|---|---|---|")
def pct_or_na(v):
    return "n/a" if np.isnan(v) else f"{100 * v:.1f}%"


def ms_or_na(v):
    return "n/a" if np.isnan(v) else f"{1000 * v:.0f}"


for n, h in STREAM_MAX.items():
    L.append(f"| {n} | {pct_or_na(h['fc_300'])} | {pct_or_na(h['fc_600'])} | {ms_or_na(h['lat_5'])} | {ms_or_na(h['lat_10'])} |")
L.append("\nTheir official AUCs (0.86 to 0.97, English, from LiveKit's published summaries) are max-over-pause numbers. A long silence alone gives about 0.92 AUC on this data "
         "(table E), so those AUCs mostly measure pause length. OpenAI's semantic VAD emits no score at 0.2 s (AUC exactly 0.5 "
         "at that point), which confirms it decides later.\n")

KEY_ROWS = [VAD, PRIMARY_PUB, "LiveKit v1-mini (text)", "LiveKit v1 (text, hosted)", "ultraVAD", A_NAME, AT, TXT, FUSE]
for k, title in [("auc", "AUC"), ("fc_600", "FC @ 600 ms"), ("lat_10", "latency @ 10 % FC (ms)")]:
    L.append(f"\n## C. {title} per language (English should reproduce LiveKit's README)\n")
    L.append("| model | " + " | ".join(LANGS) + " |")
    L.append("|---|" + "---|" * len(LANGS))
    for n in KEY_ROWS:
        L.append(f"| {n} | " + " | ".join(cell(n, l, k) for l in LANGS) + " |")

PAIRS = [
    (FUSE, AT, "what the text adds to the in-domain audio+timing GBM"),
    (LF_AT, AT, "parameter-free late fusion vs audio+timing alone"),
    (LF_ALL, LF_AT, "adding the audio transformer to text + GBM"),
    (A_NAME, AT, "transformer vs GBM on the same audio"),
    (TXT, TXT_NP, "value of ASR punctuation (offline-ASR caveat)"),
    (A_NAME, PRIMARY_PUB, "in-domain transformer vs zero-shot SmartTurn (NOT like-for-like)"),
    (FUSE, PRIMARY_PUB, "in-domain fusion vs zero-shot SmartTurn (NOT like-for-like)"),
    (FUSE, "LiveKit v1 (text, hosted)", "in-domain fusion vs zero-shot LiveKit v1 (NOT like-for-like)"),
    ("LiveKit v1-mini (text)", PRIMARY_PUB, "two published zero-shot models"),
]
PAIRED = {}
L.append("\n## D. Paired differences (A minus B). Negative FC or latency means A is better.\n")
L.append("| A | B | what it asks | dAUC [95 % CI] | dFC@600 pp [95 % CI] | dlatency@10 % ms [95 % CI] | P(A better): AUC / FC@600 / latency |")
L.append("|---|---|---|---|---|---|---|")
for a, b, what in PAIRS:
    d = paired(a, b)
    PAIRED[f"{a} - {b}"] = d
    L.append(f"| {a} | {b} | {what} | "
             f"{d['auc']['mean']:+.3f} [{d['auc']['lo']:+.3f}, {d['auc']['hi']:+.3f}] | "
             f"{100 * d['fc_600']['mean']:+.1f} [{100 * d['fc_600']['lo']:+.1f}, {100 * d['fc_600']['hi']:+.1f}] | "
             f"{1000 * d['lat_10']['mean']:+.0f} [{1000 * d['lat_10']['lo']:+.0f}, {1000 * d['lat_10']['hi']:+.0f}] | "
             f"{d['auc']['p_better']:.2f} / {d['fc_600']['p_better']:.2f} / {d['lat_10']['p_better']:.2f} |")

L.append("\n## E. Pause length alone (the cutting artifact), for scale\n")
pl = np.array([items[j]["pause_len"] for j in item_ids])
L.append(f"AUC of the true pause length for EOT vs HOLD over the same spans: {roc_auc_score(EOT.astype(int), pl):.3f}. "
         "This is not available at decision time; it is shown only to explain why max-over-pause AUCs are inflated.\n")

L.append("\n## F. Audio config choice. The primary config was picked on INNER validation only; test folds were not used.\n")
L.append("| config | inner-validation AUROC (used to pick) | OOF AUROC, 3-seed mean (not used) | single-seed OOF AUROC, min to max |")
L.append("|---|---|---|---|")
for c in CFGS:
    singles = [roc_auc_score(y_items, cva[f"{c}/seed{s}/p_sel"]) for s in SEEDS]
    ens = roc_auc_score(y_items, audio_p(c, SEEDS))
    L.append(f"| {c}{' (primary)' if c == PRIMARY else ''} | {inner[c]:.4f} | {ens:.4f} | {min(singles):.4f} to {max(singles):.4f} |")

L.append("""
## Read this before quoting any number
1. Our rows are IN-DOMAIN. Each held-out dialogue was scored by a model trained on the other four folds of the same 2,400
   turns. LiveKit publishes this set for evaluation only, so these are internal estimates, not leaderboard numbers.
   The published adapters in table A were trained elsewhere, so they are zero-shot here.
2. Punctuation in the transcripts comes from an offline ASR that saw the whole utterance, so it can encode words that come
   after the pause. Rows with punctuation match the benchmark's rules, but are optimistic for a live system. The
   'punctuation stripped' row is the conservative one.
3. A zero-delay text probe (it sees the last word) is not reported: the 0.5 s transcript lag rules it out.
4. Our models decide once, at the onset of the pause. Streaming vendors can fire later, which is why table B uses their own
   rule. Table A therefore tests one decision per pause for everyone, and it does not credit anyone for waiting.
5. Intervals cover test-dialogue sampling only. Training-seed spread is in table F.
6. Operating points (FC and latency) are picked per row by LiveKit's rule on the same spans. Everyone is treated the same way,
   but the choice is tuned on the scored data. AUC and AP are the less optimistic columns.
7. The primary audio config was chosen on inner validation (table F). Every fusion row is shown. P(better) values are uncorrected
   bootstrap proportions.
8. The English column in table C reproduces LiveKit's README (see verify_official.py). Other languages are new numbers.
""")

md = "\n".join(L)
suffix = "_smoke" if SMOKE else ""
with open(f"{RESULTS}/STEP12_tables{suffix}.md", "w") as f:
    f.write(md)
summary = dict(
    common_spans=len(common), common_turns=N_TURNS, primary_audio=PRIMARY, inner_validation=inner, n_boot=N_BOOT,
    n_boot_lang=N_BOOT_LANG,
    rows={n: dict(kind=r["kind"], note=r["note"], point=POINT[n]["all"], ci={k: ci(n, "all", k) for k in KEYS})
          for n, r in ROWS.items()},
    per_language={n: {l: POINT[n][l] for l in LANGS} for n in ROWS},
    streaming_max_mode=STREAM_MAX, paired=PAIRED,
)
with open(f"{RESULTS}/step12_results{suffix}.json", "w") as f:
    json.dump(summary, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(md)
