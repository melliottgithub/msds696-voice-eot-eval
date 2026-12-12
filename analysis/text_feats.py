"""
text_feats.py - causal text + timing features for every pause, built from the dataset's ASR `words` and prior `messages`.

Visibility (what a real system could know at decision time):
  official : benchmark rule at the 0.2 s score point with 0.5 s transcript lag -> words with end <= start - 0.3
  lag0     : optimistic zero-latency ASR -> words with end <= start (+ 0.01 tolerance)
Nothing after the pause start is used: no `duration`, no total span count, no later words, no pause length.
`messages[-1]` (the assistant's preceding utterance) and the dialogue history are legitimately available at decision time.

Variants: punct=True keeps the ASR punctuation attached to words (as the benchmark's own text models see it);
punct=False strips it, to measure how much of the signal is the (offline-ASR) punctuation itself.
"""
import re

import duckdb
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import FeatureHasher

from common import DATA, LANGS, load_cache

N_HASH = 2 ** 17
_P_TRAIL = re.compile(r"([.!?,;:…]+)$")
_NONWORD = re.compile(r"[^\w\s]", re.UNICODE)

DENSE_NAMES = ["n_vis", "log_n_vis", "vis_dur", "wps", "gap_to_cutoff", "n_sent_end", "n_comma", "last_terminal", "last_comma",
               "a_len", "a_question", "has_assistant", "span_index", "prev_pause_len", "speech_run", "start", "log_start"]


def norm_tok(w):
    return _NONWORD.sub("", w.lower()).strip()


def trail(w):
    m = _P_TRAIL.search(w.strip())
    return m.group(1)[-1] if m else "_"


def last_sentence(msg):
    parts = [s for s in re.split(r"(?<=[.!?])\s+", msg.strip()) if s]
    return parts[-1] if parts else ""


def load_rows():
    """Yield per-row dicts in exactly the order of common.build_items() (skipping rows without spans)."""
    con = duckdb.connect()
    for lang in LANGS:
        rows = con.execute(f'SELECT id, language, silence_spans, words, messages FROM "{DATA}/{lang}_validation.parquet"').fetchall()
        for rid, language, spans, words, messages in rows:
            if not spans:
                continue
            yield rid, language, spans, words or [], messages or []


def build(items, cutoff_mode="official", punct=True):
    """Returns (X_hash csr [N, N_HASH], dense float [N, len(DENSE_NAMES)], texts list[str])."""
    assert cutoff_mode in ("official", "lag0")
    feats, dense, texts = [], [], []
    k = 0
    for rid, language, spans, words, messages in load_rows():
        a_msg = ""
        if messages:
            last = messages[-1]
            a_msg = (last.get("content") or "") if last.get("role") == "assistant" else ""
        a_last = last_sentence(a_msg)
        a_toks = [norm_tok(t) for t in a_last.split() if norm_tok(t)]
        for i, s in enumerate(spans):
            it = items[k]
            assert it["conv"] == rid and it["i"] == i, (k, rid, it["conv"], i, it["i"])
            st = float(s["start"])
            cutoff = st - 0.3 + 1e-6 if cutoff_mode == "official" else st + 0.01
            vis = [w for w in words if float(w["end"]) <= cutoff]
            raw = [str(w["word"]).strip() for w in vis]
            toks = [norm_tok(w) for w in raw]
            d = {}
            L = language
            if toks:
                last_tok = toks[-1]
                d[f"L1={last_tok}"] = 1
                d[f"L1|{L}={last_tok}"] = 1
                if len(toks) > 1:
                    d[f"L2={' '.join(toks[-2:])}"] = 1
                if len(toks) > 2:
                    d[f"L3={' '.join(toks[-3:])}"] = 1
                for t in toks[-8:]:
                    d[f"W={t}"] = 1
                for a, b in zip(toks[-4:], toks[-3:]):
                    d[f"BG={a}_{b}"] = 1
                if punct:
                    d[f"P1={trail(raw[-1])}"] = 1
                    d[f"P1|{L}={trail(raw[-1])}"] = 1
                    if len(raw) > 1:
                        d[f"P2={trail(raw[-2])}"] = 1
                    d[f"P12={trail(raw[-1])}{trail(raw[-2]) if len(raw) > 1 else '^'}"] = 1
            else:
                d["EMPTY"] = 1
            d[f"LANG={L}"] = 1
            if a_msg:
                d["A_Q"] = int(a_msg.strip().endswith("?"))
                d["A_QL=" + L] = int(a_msg.strip().endswith("?"))
                for t in a_toks[-10:]:
                    d[f"AW={t}"] = 1
                if a_toks:
                    d[f"AF={a_toks[0]}"] = 1
                    d[f"AL={' '.join(a_toks[-2:])}"] = 1
            else:
                d["A_NONE"] = 1
            n_vis = len(toks)
            vis_dur = max(cutoff - float(vis[0]["start"]), 0.0) if vis else 0.0
            wps = n_vis / max(vis_dur, 0.5) if n_vis else 0.0
            gap = min(max(cutoff - float(vis[-1]["end"]), 0.0), 3.0) if vis else 3.0
            n_sent = sum(1 for w in raw if trail(w) in ".!?") if punct else 0
            n_comma = sum(1 for w in raw if trail(w) in ",;:") if punct else 0
            dense.append([n_vis, np.log1p(n_vis), vis_dur, wps, gap, n_sent, n_comma,
                          float(punct and bool(raw) and trail(raw[-1]) in ".!?"), float(punct and bool(raw) and trail(raw[-1]) in ",;:"),
                          len(a_msg.split()), float(a_msg.strip().endswith("?")), float(bool(a_msg)),
                          i, it["prev_pause_len"], it["speech_run"], st, np.log1p(st)])
            feats.append(d)
            texts.append(" ".join(raw))
            k += 1
    assert k == len(items)
    X = FeatureHasher(n_features=N_HASH, input_type="dict", alternate_sign=False).transform(feats).tocsr()
    X.data = np.minimum(X.data, 1.0)
    return X, np.asarray(dense, dtype=np.float64), texts


if __name__ == "__main__":
    _, items = load_cache()
    for mode in ("official", "lag0"):
        X, D, T = build(items, mode, True)
        vis = (D[:, 0] > 0).mean()
        print(f"{mode:9s} hashed nnz/row {X.nnz / X.shape[0]:.1f}  items with >=1 visible word {vis:.1%}  median visible words {np.median(D[:, 0]):.0f}")
        for j in [1500, 4000]:
            print("   ", items[j]["conv"], f"span {items[j]['i']} start {items[j]['start']:.2f} EOT={items[j]['is_eot']}:", repr(T[j][-90:]))
