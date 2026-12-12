"""
cv_audio.py - honest audio-only transformer rows: 5-fold CV grouped by dialogue.

Per (config, seed, fold):
  test  = the fold (never used for training, selection or thresholds)
  pool  = other 4 folds, split BY DIALOGUE GROUP into train (85 %) and inner validation (15 %)
  train = same loop as src/twelve_hour_engine.py (AdamW wd 1e-2, cosine to 1e-6, clip 1.0, batch 32, train-time
          gain/noise augmentation), 30 epochs; epoch chosen by deterministic inner-validation AUROC (not loss);
  output = P(EOT) and the 4 VAP-bin probabilities for the test fold at the chosen epoch (and at the last epoch).
Audio = the causal window that ENDS AT THE PAUSE START (same as training in the sweeps); the 0.2 s silence tail the
harness would append is NOT given to the model (see results: digital-zero tail artifact).

usage: cv_audio.py [--smoke] [--cfg NAME ...] [--seeds 0 1 2] [--epochs 30]
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from common import CACHE, MAX_CTX, SR, AsymmetricTurnTakingLoss, VoiceActivityProjectionModel, load_cache
from protocol import get_folds

CONFIGS = {
    "tiny_c20_asym": dict(d=128, L=2, ctx=2.0, lr=2e-4, loss="asym"),
    "tiny_c15_asym": dict(d=128, L=2, ctx=1.5, lr=2e-4, loss="asym"),
    "tiny_c20_bce": dict(d=128, L=2, ctx=2.0, lr=2e-4, loss="bce"),
    "mid_c20_asym": dict(d=256, L=4, ctx=2.0, lr=1.5e-4, loss="asym"),
}

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--cfg", nargs="*", default=list(CONFIGS))
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--out", default="cv_audio")
args = ap.parse_args()

device = "cuda"
win, _ = load_cache()
items, keys, fold = get_folds()
N = len(items)
y_np = np.array([it["is_eot"] for it in items], dtype=np.float32)
y_all = torch.tensor(y_np)
vap_all = torch.tensor([it["vap"] for it in items], dtype=torch.float32)


def auroc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")


def inner_split(pool_idx, seed, k, frac=0.15):
    r = np.random.default_rng(10_000 + 100 * seed + k)
    g = np.array(sorted(set(keys[pool_idx])))
    r.shuffle(g)
    val_g = set(g[: int(frac * len(g))])
    va = np.array([j for j in pool_idx if keys[j] in val_g])
    tr = np.array([j for j in pool_idx if keys[j] not in val_g])
    return tr, va


def predict(model, W, idx):
    model.eval()
    pe, pv = [], []
    with torch.no_grad():
        for b in range(0, len(idx), 512):
            x = W[torch.as_tensor(idx[b:b + 512], device=device)].float() / 32768.0
            el, vl = model(x)
            pe.append(torch.sigmoid(el).float().cpu().numpy())
            pv.append(torch.sigmoid(vl).float().cpu().numpy())
    return np.concatenate(pe), np.concatenate(pv)


def run_one(cfg_name, cfg, seed, k, W, epochs):
    test_idx = np.flatnonzero(fold == k)
    pool_idx = np.flatnonzero(fold != k)
    tr_idx, va_idx = inner_split(pool_idx, seed, k)
    torch.manual_seed(1000 * seed + k)
    np.random.seed(1000 * seed + k)
    gen = torch.Generator(device=device).manual_seed(1000 * seed + k)
    model = VoiceActivityProjectionModel(d_model=cfg["d"], num_layers=cfg["L"], nhead=8 if cfg["d"] >= 512 else 4,
                                         dim_feedforward=cfg["d"] * 4).to(device)
    asym = AsymmetricTurnTakingLoss(false_cutoff_weight=3.0).to(device)
    opt = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    spe = (len(tr_idx) + 31) // 32
    sched = CosineAnnealingLR(opt, T_max=spe * epochs, eta_min=1e-6)
    best = dict(auc=-1.0, epoch=0)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_idx), generator=torch.Generator().manual_seed(1_000_000 * seed + 1000 * k + epoch))
        for b in range(0, len(tr_idx), 32):
            sel = torch.as_tensor(tr_idx[perm[b:b + 32].numpy()], device=device)
            x = W[sel].float() / 32768.0
            g = torch.empty(x.size(0), 1, device=device).uniform_(0.7, 1.3, generator=gen)
            x = x * g + torch.randn(x.shape, device=device, generator=gen) * 0.003
            t = y_all[sel.cpu()].to(device)
            tv = vap_all[sel.cpu()].to(device)
            opt.zero_grad()
            el, vl = model(x)
            if cfg["loss"] == "asym":
                loss, _ = asym(el, vl, t, tv)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(el, t) + 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(vl, tv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()
        pv_e, _ = predict(model, W, va_idx)
        va_auc = auroc(y_np[va_idx], pv_e)
        pt_e, pt_v = predict(model, W, test_idx)
        curve.append(dict(epoch=epoch, inner_val_auroc=va_auc, test_auroc=auroc(y_np[test_idx], pt_e)))   # test AUROC logged, never used to select
        if va_auc > best["auc"]:
            best = dict(auc=va_auc, epoch=epoch, p=pt_e.copy(), v=pt_v.copy())
    return best, dict(p=pt_e, v=pt_v), curve, test_idx


results = {}
meta = {}
t_all = time.time()
for cfg_name in args.cfg:
    cfg = CONFIGS[cfg_name]
    ctx = int(cfg["ctx"] * SR)
    W = torch.from_numpy(np.ascontiguousarray(win[:, MAX_CTX - ctx:])).to(device)
    for seed in args.seeds:
        p_sel = np.full(N, np.nan, dtype=np.float32)
        p_last = np.full(N, np.nan, dtype=np.float32)
        v_sel = np.full((N, 4), np.nan, dtype=np.float32)
        sel_epochs, curves = [], []
        t0 = time.time()
        for k in range(1 if args.smoke else 5):
            best, last, curve, test_idx = run_one(cfg_name, cfg, seed, k, W, 2 if args.smoke else args.epochs)
            p_sel[test_idx] = best["p"]
            v_sel[test_idx] = best["v"]
            p_last[test_idx] = last["p"]
            sel_epochs.append(best["epoch"])
            curves.append(curve)
            print(f"{cfg_name} seed={seed} fold={k} sel_epoch={best['epoch']:2d} inner_val_auroc={best['auc']:.3f} "
                  f"test_auroc(sel)={auroc(y_np[test_idx], best['p']):.3f} test_auroc(last)={auroc(y_np[test_idx], last['p']):.3f}", flush=True)
        done = ~np.isnan(p_sel)
        print(f"== {cfg_name} seed={seed}: OOF AUROC (sel) {auroc(y_np[done], p_sel[done]):.4f}  (last) {auroc(y_np[done], p_last[done]):.4f}  "
              f"epochs {sel_epochs}  {time.time() - t0:.0f}s", flush=True)
        results[f"{cfg_name}/seed{seed}/p_sel"] = p_sel
        results[f"{cfg_name}/seed{seed}/p_last"] = p_last
        results[f"{cfg_name}/seed{seed}/v_sel"] = v_sel
        meta[f"{cfg_name}/seed{seed}"] = dict(sel_epochs=sel_epochs, curves=curves)
        if not args.smoke:
            np.savez_compressed(f"{CACHE}/{args.out}.npz", **results)
            json.dump(meta, open(f"{CACHE}/{args.out}_meta.json", "w"))
    del W
    torch.cuda.empty_cache()
print(f"all done in {(time.time() - t_all) / 60:.1f} min")
