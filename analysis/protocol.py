"""
protocol.py - one shared evaluation protocol for every model row (ours and published).

* items: the 6,718 pause events of the six local eot-bench parquets, aligned with the harness span set
  (id, span_index).  `span_index` is the position in the row's silence_spans list, as in the harness.
* folds: 5 folds grouped by reconstructed DIALOGUE/CALL (groups.py), balanced by item count, stratified by language.
  Every learned model in step 1/2 (audio transformers, GBMs, text models, fusion) uses these same folds, so all
  out-of-fold (OOF) predictions are comparable and can be stacked.
* scoring: a per-item probability vector p (decision at the 0.2 s official score point) is expanded onto the harness'
  own prediction grid (taken from the published SmartTurn artifact) and scored with the vendored OFFICIAL metrics.
"""
import json
import os

import numpy as np
import pandas as pd

from common import CACHE, LAB, LANGS, load_cache
from groups import dialogue_keys
import official as O

PRED = f"{LAB}/third_party/eot_published_predictions"
TEMPLATE_MODEL = "smart_turn_audio_adapter__cb4f57229a"
SCORE_POINT = 0.2
N_FOLDS = 5


def load_items():
    _, items = load_cache()
    keys = np.array(dialogue_keys(items))
    return items, keys


def make_folds(items, keys, n_folds=N_FOLDS, seed=0):
    """Greedy balanced assignment of dialogue groups to folds, per language, deterministic."""
    rng = np.random.default_rng(seed)
    fold = np.full(len(items), -1, dtype=int)
    for lang in LANGS:
        idx = np.array([j for j, it in enumerate(items) if it["lang"] == lang])
        groups = {}
        for j in idx:
            groups.setdefault(keys[j], []).append(j)
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: -len(groups[g]))     # stable: ties keep the shuffled order
        load = np.zeros(n_folds)
        for g in order:
            f = int(np.argmin(load))
            for j in groups[g]:
                fold[j] = f
            load[f] += len(groups[g])
    assert (fold >= 0).all()
    return fold


def get_folds():
    path = f"{CACHE}/folds_proper.json"
    items, keys = load_items()
    if os.path.exists(path):
        fold = np.array(json.load(open(path))["fold"])
        assert len(fold) == len(items)
    else:
        fold = make_folds(items, keys)
        json.dump({"fold": fold.tolist(), "n_folds": N_FOLDS, "note": "balanced dialogue-group folds per language, seed 0"}, open(path, "w"))
    # no dialogue group may straddle folds
    for g in set(keys):
        assert len({fold[j] for j in np.flatnonzero(keys == g)}) == 1
    return items, keys, fold


_template = None


def template():
    """Harness prediction grid (id, language, span_index, timestamp, silence_dur, label) from a published artifact."""
    global _template
    if _template is None:
        parts = [pd.read_parquet(f"{PRED}/{TEMPLATE_MODEL}/{l}/predictions.parquet") for l in LANGS]
        t = pd.concat(parts, ignore_index=True)[["id", "language", "span_index", "timestamp", "silence_dur", "label"]]
        _template = t
    return _template


def to_predictions(items, p):
    """Expand a per-item P(EOT) vector (decision at onset / score point, held constant over the silence) to the harness grid."""
    t = template()
    table = pd.DataFrame({"id": [it["conv"] for it in items], "span_index": [it["i"] for it in items], "p_eot": np.asarray(p, dtype=float)})
    out = t.merge(table, on=["id", "span_index"], how="left", validate="many_to_one")
    assert out["p_eot"].notna().all(), "template spans missing from items"
    return out


def check_alignment(items):
    t = template()
    spans = t[["id", "span_index", "label"]].drop_duplicates()
    ours = pd.DataFrame({"id": [it["conv"] for it in items], "span_index": [it["i"] for it in items],
                         "label": ["eot" if it["is_eot"] else "hold" for it in items]})
    m = spans.merge(ours, on=["id", "span_index"], how="outer", suffixes=("_tmpl", "_ours"), indicator=True)
    assert (m["_merge"] == "both").all(), m["_merge"].value_counts()
    assert (m["label_tmpl"] == m["label_ours"]).all()
    return len(spans)


def score(items, keys, p, name=None, n_boot=0, seed=0):
    """Official scoring of one prediction vector. Returns dict(overall, per_lang, scored, ci)."""
    pred = to_predictions(items, p)
    scored = O.scored_table(pred, SCORE_POINT)
    gmap = {(it["conv"], it["i"]): keys[j] for j, it in enumerate(items)}
    scored["group"] = [gmap[(i, s)] for i, s in zip(scored["id"], scored["span_index"])]
    scored["language"] = scored["id"].str.split("__").str[0]
    res = {"name": name, "overall": O.headline(scored), "scored": scored, "per_lang": {}}
    for l in LANGS:
        res["per_lang"][l] = O.headline(scored[scored["language"] == l])
    if n_boot:
        boot = O.bootstrap(scored, scored["group"].to_numpy(), n_boot=n_boot, seed=seed)
        res["boot"] = boot
        res["ci"] = {k: O.ci(boot, k) for k in O.KEYS + ["auc", "ap"]}
    return res


def published_scored(model_dir, items, keys, langs=LANGS):
    """Published model's committed predictions restricted to our six languages, scored with the same code."""
    parts = [pd.read_parquet(f"{PRED}/{model_dir}/{l}/predictions.parquet") for l in langs]
    pred = pd.concat(parts, ignore_index=True)
    sp = json.load(open(f"{PRED}/{model_dir}/en/metrics__summary.json"))["operating_points"]["5pct"]["score_point_s"]
    if sp is None:       # streaming adapters are scored in the harness' 'max' mode; no single-score-point table exists
        return None, pred, None
    scored = O.scored_table(pred, sp)
    gmap = {(it["conv"], it["i"]): keys[j] for j, it in enumerate(items)}
    scored["group"] = [gmap[(i, s)] for i, s in zip(scored["id"], scored["span_index"])]
    scored["language"] = scored["id"].str.split("__").str[0]
    return scored, pred, sp


if __name__ == "__main__":
    items, keys, fold = get_folds()
    n = check_alignment(items)
    print(f"alignment OK: {n} harness spans == {len(items)} local items (ids, span_index, labels identical)")
    print("folds:", np.bincount(fold).tolist(), "groups:", len(set(keys)))
    y = np.array([it["is_eot"] for it in items])
    for k in range(N_FOLDS):
        m = fold == k
        langs = pd.Series([items[j]["lang"] for j in np.flatnonzero(m)]).value_counts().to_dict()
        print(f"  fold {k}: n={m.sum()} EOT={y[m].mean():.3f} langs={langs}")
    # sanity: scoring the all-0.5 vector and the pause-length oracle
    p0 = np.full(len(items), 0.5)
    r = score(items, keys, p0, "const0.5")
    print("const 0.5:", {k: round(v, 4) for k, v in r["overall"].items()})
