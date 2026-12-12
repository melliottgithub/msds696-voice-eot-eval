# MSDS 696 VAP/EOT model audit — 2026-10-26

Scope: the 113 checkpoints trained on Colab 2026-10-25 21:23 → 2026-10-26 09:24 (T4 edge sweep 72, L4 context sweep 35,
A100 deep sweep 6), re-scored locally on the RTX 5080. No Colab units were spent (balance 4809.08 before and after; 0 sessions).
Everything here is reproducible from `lab/eval_audit/` (see "Commands"). `src/`, `checkpoints/`, `data/` were not modified.

## Corrections, 2026-10-27 (read first)

1. The B3 and B5 baselines, and the latency section that uses them, counted ASR words that end inside the benchmark's
   0.5 s transcript lag. The causal review found it. The feature is fixed in `common.py`, and `visibility_check.py` passes
   with 0 mismatches. Corrected numbers (dialogue-grouped): B3 causal metadata 0.608 on the engine validation split (was
   0.653), 0.641 on the full set. B5 GBM 0.780 validation (was 0.795), 0.787 full set. B4 0.694 unchanged.
   Latency at a 5 % false-cutoff budget: timer 1.10 s, best B5 hybrid 1.06 s (was 1.03 s). At 11 %: timer 0.85 s,
   B5 hybrid 0.73 s (was 0.71 s).
2. The text rows "LR on transcript prefix 0.869" and "punctuation-of-last-word rule 0.794" used zero-delay words and are
   not valid. The rule-compliant text model is 0.763 (`STEP12_tables.md`, text LR with ASR punctuation).
3. The overnight-checkpoint numbers in sections 2 and 3 are unaffected, because those models use audio before the pause only.
4. Quote `results/STEP12_tables.md` for every number from here on.

## 1. One-glance verdict

```
 what the sweeps reported            what the models are worth                what the task needs
 ───────────────────────            ─────────────────────────                ───────────────────
 val acc 64–69 %  (1343 pauses,     AUROC 0.70–0.75 on the same split        eot-bench scoring: FC rate @300/600 ms,
 pause-level split, augmented,      0.70–0.72 on unseen dialogues             latency @5%/10% FC, dialogue-grouped
 selection reused)                  below a punctuation rule (0.79)           → weakest open model AUC 0.845,
 "0.0 % false cutoff" = predicts    below a GBM on cheap features (0.79)      LiveKit v1 0.969, SOTA 0.976
 HOLD for everything                text-only LR 0.87
```

* **More training of the current pipeline: no.** Every config lands in the same band; the capacity axis is flat
  (0.44M ≈ 3.2M ≈ 14M params) and the 38–51M A100 models are the *worst* (AUROC 0.66–0.70). Their best losses
  (0.541–0.560) sit on the loss's constant-predictor floor (0.5441 at p=0.300 for every fc_weight, verified).
* **More evaluation: yes, first.** The reported numbers cannot answer the proposal's question (latency < 300 ms at
  FIR < 5 % vs a silence timer). The pause-level split leaks (81 % of val pauses have siblings in train), val was
  augmented, the best-of-60–300-epochs val loss was reused as the report, and accuracy at 0.5 on a 64 %-HOLD set is
  an operating-point count, not discrimination. The harness in `lab/eval_audit/` now gives AUROC/AP/F1/ECE,
  per-language and dialogue-bootstrap CIs, the FC-vs-latency tradeoff, and six baselines.
* **Rerun the big models: no.** Bigger and longer-context is monotonically worse here; the learning curve says the
  bottleneck is *data* (test AUROC 0.59 → 0.65 → 0.71 at 25/50/100 % of training dialogues, still rising) and
  *approach* (from scratch on 2,400 turns vs. pretrained speech encoders on 10^5 clips in every published system).
* **Hard constraint discovered:** the training data *is* the benchmark's only split (`livekit/eot-bench-data`,
  `validation`, 5,454 rows / 14 languages, no train split). Training on it makes every number leaderboard-incomparable,
  and the English EOT pause is a cut artifact (exactly 1.500 s in all 400 rows).

## 2. Results table (engine val split unless stated; deterministic re-scoring, no augmentation)

| model / baseline | params | ctx | reported acc | AUROC [95 % CI, dialogue bootstrap] | AP | acc@0.5 | best acc (thr) | FC@0.5 | missed EOT@0.5 | ECE | AUROC scored pauses* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| always-HOLD | – | – | – | 0.500 | 0.360 | 0.640 | 0.640 | 0.000 | 1.000 | – | majority 0.561 |
| **best L4: l4/19** (d384, 8 L) | 14.3M | 1.5 s | 0.670 | **0.749** [0.724, 0.776] | 0.598 | 0.675 | 0.701 (0.45) | 0.052 | 0.810 | 0.099 | 0.757 |
| best T4: t4/19 (d128, 2 L) | 0.44M | 2.0 s | 0.652 | 0.740 [0.713, 0.768] | 0.589 | 0.646 | 0.690 (0.40) | 0.004 | 0.977 | 0.127 | 0.734 |
| best A100: a100/4 (d512, 12 L) | 38.0M | 4.0 s | 0.667 | 0.699 [0.669, 0.728] | 0.539 | 0.675 | 0.675 (0.50) | 0.088 | 0.745 | 0.072 | 0.699 |
| A100 trials 2, 5, 6 (d512, 16 L) | 50.6M | 5–6 s | 0.640 | 0.68–0.69 | 0.53 | 0.640 | 0.66–0.67 | 0.000 | 1.000 | – | collapsed at 0.5 |
| B3 LR, causal metadata | – | – | – | 0.653 [0.623, 0.681] | 0.475 | 0.657 | 0.657 | | | | |
| B4 LR, causal acoustic stats (last 1–2 s) | – | – | – | 0.694 [0.665, 0.724] | 0.528 | 0.660 | 0.674 | | | | 0.702 |
| **B5 GBM, causal metadata + acoustic** | – | – | – | **0.795** [0.771, 0.820] | 0.665 | 0.733 | 0.733 | | | | 0.797 |
| text: punctuation-of-last-word rule | – | – | – | 0.794 | – | 0.795 | | | | | |
| text: LR on transcript prefix (5-fold by dialogue) | – | – | – | 0.869 | 0.760 | 0.803 | | | | | |
| B2 LR on pause length (NOT causal: it is the future) | – | – | – | 0.932 | 0.825 | 0.869 | 0.877 | | | | |
| B6 GBM + pause length (NOT causal, upper reference) | – | – | – | 0.991 | 0.979 | 0.957 | | | | | |

\* benchmark-scored pauses: HOLD 0.2–5.0 s kept (1,099 of 1,343 val items; majority 0.561). Published AUC on this
filter (English): SmartTurn v3.2 0.845, LiveKit v1 0.969, p99lab turn-1 0.976.

Sweep means (val AUROC, deterministic): T4 d128/2L 0.723 ± 0.008 (n=24) · d256/4L 0.725 ± 0.009 · d256/6L 0.712 ± 0.012;
L4 ctx 1.5 s 0.731 · 2 s 0.714 · 3 s 0.701 · 4 s 0.690 · 5 s 0.699 · 6 s 0.694 (n=5–6 each);
A100 4 s/12L 0.687 · 5 s/16L 0.687 · 6 s/16L 0.663 (n=2). Per-language (T4 mean): en 0.70, es 0.72, fr 0.74, de 0.71,
it 0.76, pt 0.69. VAP horizon heads: per-bin AUROC 0.63–0.71 (targets are 95 % determined by is_eot).

**Local controlled retrain** (tiny d128/2L and mid d256/4L, 2 seeds each, dialogue-level TEST set of 1,299 pauses from
419 held-out dialogue groups, same training loop as the engine):

| split used for train/val | val AUROC at selected epoch | TEST AUROC at that epoch | inflation | selected epoch (of 60/80) |
|---|---|---|---|---|
| pause-level (engine protocol), val augmented | 0.746–0.747 | 0.701–0.716 | +0.03 to +0.05 | 10–15 |
| dialogue-level, val augmented | 0.755–0.758 | 0.701–0.709 | +0.05 | 11–15 |
| dialogue-level, val deterministic | 0.730–0.731 | 0.702–0.704 | +0.03 | 5–10 |
| GBM B5 on the same TEST dialogues | – | 0.778 [0.750, 0.806] | – | – |
| rerun with the reconstructed call ids for de/es/fr/it/pt (`groups.py`, 478 call groups), tiny, 2 seeds: pause-level | 0.723–0.730 | 0.699–0.709 | +0.02 | 10–17 |
| … dialogue-level, val augmented / deterministic | 0.698–0.727 / 0.664–0.692 | 0.703–0.707 / 0.660–0.715 | +0.01 / ≈ 0 | 12–15 / 5–15 |

Test AUROC peaks at epoch 8–15 and decays afterwards in every run; val loss tracks test AUROC only loosely (Spearman
−0.1 to −0.7 across epochs). Learning curve (dialogue-level, deterministic val, test AUROC): 25 % of training dialogues
0.59–0.62 · 50 % 0.62–0.65 · 100 % 0.70–0.71. Run-to-run noise at a fixed seed ≈ ±0.01 (non-deterministic GPU kernels).

**Latency vs false-interruption (the proposal's actual question), engine val split:** a plain silence timer has FIR 11.0 %
at 0.8 s, 6.9 % at 1.0 s, 4.1 % at 1.2 s. With any current scorer as "commit at onset if P(EOT) ≥ θ, else timer", the
best mean latency at a 5 % FIR budget is 1.03 s (B5) vs 1.10 s for the timer alone; at an 11 % budget 0.71 s (B5) /
0.79 s (l4/19) vs 0.85 s. Using the model only to *extend* the timer on predicted HOLDs gains ≤ 0.16 s at equal FIR.
The proposal's "< 300 ms at < 5 % FIR" is out of reach of every scorer here by a wide margin, including the timer.

## 3. Diagnosis (which of a / b / c, with numbers)

**(a) Training problem: partly, and mostly in the loss/selection design, not in capacity.**
* The reported "collapse" trials are real: 4 checkpoints predict EOT for nothing at 0.5 (A100 #2 #5 #6, L4 #25), and
  7 trials report acc = 860/1343 = 0.6403574 exactly. But the checkpoints are not constant predictors: their AUROC is
  0.68–0.69. Probabilities are compressed into ~[0.2, 0.65] because the loss's asymmetric wall is at p > 0.3
  (`src/loss.py:35`) while the metric thresholds at 0.5, and the loss's own optimum for a constant output is p = 0.300
  (loss 0.5441). Accuracy at 0.5 therefore measures how many EOTs the model dares to call, not discrimination
  (across the 113 trials reported acc correlates 0.86 with FC rate and only 0.21–0.44 with AUROC).
* Selection = min *augmented* val loss over 60–300 epochs; the best epoch is 5–15 everywhere, so 85–95 % of every
  trial's GPU time (and all of the A100's 2.2 h/trial) produced nothing that was kept. No seed is set; "repeats" are
  uncontrolled.
* fc_weight 3.5–4.5 did reach the loss (the 12 h engine passes it; my first-pass claim that it was hard-coded applied
  only to `train.py`, whose runs returned no checkpoints). Within the A100 sweep collapse vs fc_weight is confounded
  with model size and lr (n=2 per config), so it cannot be attributed.
* Capacity: ANOVA on val loss finds configs differ only by *context* (shorter = better, η² = 0.55 on L4) and, weakly
  and reversed, by size (smallest T4 model best). On accuracy/FC no sweep separates its configs (p = 0.2–0.9).

**(b) Evaluation problem: yes, this is the main one.**
* Pause-level random split: 81 % of val pauses come from clips that also have pauses in train; the local experiment
  puts the resulting AUROC inflation at +0.03–0.05, and the same 1,343 items selected and reported all 113 trials
  (no test set). Augmenting val adds ±0.01 accuracy jitter per pass (6–14 % of items flip at 0.5).
* The label is "last pause of the clip"; the EOT pause length is a cut artifact (1.500 s for all English rows), so any
  metric that can see the pause (pause-length AUROC 0.93) is meaningless; the model is causal and does not see it, which
  is correct, but the eval protocol must mirror the benchmark's (scored HOLDs 0.2–5 s; FC at latency budgets).
* The data are the benchmark's *evaluation* rows. The benchmark norm (and leaderboard comparability) requires that
  eot-bench never be used to train, select or threshold.

**(c) Capacity/data problem: data yes, capacity no.** The learning curve is still rising steeply at 100 % of the
2,400 turns; bigger models are worse at this data size; every published competitive detector starts from a pretrained
speech encoder and trains on 10^5 clips (SmartTurn v3.2: 270,946 clips, 23 languages incl. all six here, CC-BY-4.0).
"Bigger" is the wrong axis; "pretrained + more (non-benchmark) data + text channel" is the documented one.

## 4. Ranked plan (cost in Colab units; observed rates A100-HM 6.77/h, A100 5.3/h, L4 1.54/h, T4-HM 1.27/h)

| # | action | units | expected gain | why this rank |
|---|---|---|---|---|
| 0 | Stop launching sweeps on the current pipeline. | 0 | avoids ~120 units/night for nothing | all configs in one band; loss on the floor; val leaky and reused |
| 1 | Adopt the benchmark protocol for every number: dialogue-grouped splits (`groups.py` keys), no val augmentation, scored-pause filter, AUROC/AP + FC@300/600 ms + latency@5 %/10 % FC, dialogue-bootstrap CIs, baseline rows (always-HOLD, silence timer, GBM B5, punctuation rule). Run the official `eot-harness` with the SmartTurn/VAP/VAD adapters for the comparison rows. | 0 (CPU/local) | honest, leaderboard-comparable numbers; makes the proposal's Wilcoxon/CI section runnable | every later decision depends on it; this is the practicum "floor" |
| 2 | Add the text channel: the parquet already carries ASR `words` and prior `messages`; a punctuation rule scores 0.79 and a transcript LR 0.87 vs 0.75 audio-only. Report audio-only, text-only and late fusion (GBM/LR over acoustic + text features) as three rows. | 0 | likely the largest cheap gain toward the 5 % FIR line; the leaderboard leader is text-only | zero cost, already-present features |
| 3 | Get non-benchmark training data: the SmartTurn v3 training set (CC-BY-4.0, ~271k clips, incl. en/es/fr/de/it/pt) and/or your own Zoom/LiveKit recordings. Keep eot-bench strictly for evaluation. | 0 (download; tens of GB, stage on Drive before any Colab job) | fixes "trained on the eval set" and the data starvation at the same time | the learning curve says data is the bottleneck |
| 4 | Replace from-scratch with a pretrained encoder + small head: Whisper-tiny/base encoder (SmartTurn recipe, BSD-2) or wav2vec2-base/HuBERT (Apache-2). Train on #3 data, evaluate with #1. Start on the RTX 5080 (free, fits); use Colab only for the 3-seed confirmation. | local 0; L4 confirmation ≈ 3 seeds × 3–5 h ≈ 15–25 (estimate) | published fine-tunes gain +15–17 AUROC points from the same starting point (0.75 → 0.92 in TamilEOT); target ≥ 0.85 scored-pause AUROC | the only path with evidence of reaching benchmark-grade numbers |
| 5 | If a from-scratch transformer row is still wanted (ablation for the report): tiny config (0.44M), ctx 1.5–2 s, plain BCE with pos_weight (or align the asymmetric wall with the operating threshold), seeds set, AUROC-based early stopping ≤ 20 epochs, no val augmentation. 3 configs × 3 seeds on T4. | ≈ 2–3 | same ≈ 0.72–0.75; it is the ablation row, not the headline | cheap, needed for the "what we tried" narrative only |
| 6 | Pull the other 8 eot-bench languages (ar, hi, id, ja, ko, nl, tr, zh; 3,054 rows) as additional *evaluation* languages, never as training data. | 0 | multilingual story for the report | only after #1 |
| 7 | Rerun the A100 deep configs. **Not recommended.** 2.2 h/trial × 6.77 u/h ≈ 15 units per trial; 3 seeds × 3 configs ≈ 135 units for models that score 0.05 AUROC below a 0.44M-param model. | 135 | none expected | capacity axis is flat-to-negative here |

**Stop rule.** 3 seeds per config; report mean ± SD and the dialogue-bootstrap 95 % CI; call a config better only when
its mean beats the other by > 2× the pooled within-config SD (≈ 0.02 AUROC at the observed SD ≈ 0.01) *and* the CIs do not
overlap; stop scaling data/epochs when the last doubling adds < 0.01 test AUROC; the 12 h-clock must never truncate the
last trial silently (the last trial of all three sweeps was cut at 11 %, 14 % and 32 % of its epochs and is unflagged).

**Decision asked of you before any units are spent:** approve #1–#2 (local, free) now; #3–#4 need your go on the data
download (disk) and on the first L4 session (≈ 15–25 units); #7 is declined unless you want it for the narrative.

## 5. Corrections to the orchestrator's first-pass summary (2026-10-26 morning)
* "T4 report is a byte copy of the L4 report": wrong. The T4 tarball was packed with `./` members (`pack_t4.py`) and
  extracted flat into `checkpoints/`; `checkpoints/experiment_report.jsonl`, `t4_experiment_report.jsonl` and
  `t4_edge_distillation/experiment_report.jsonl` are three copies of the **T4** report; the L4 report is
  `checkpoints/l4_context_scaling/experiment_report.jsonl` (35 trials, 6 context configs). The T4 sweep ran on its own
  (Tesla T4, 72 trials).
* "fc_weight sweep did nothing": wrong for the 12 h engine (it passes it); true only for `train.py`.
* "acc 64.04 % = collapse": right in 4 cases (0 EOT predictions), coincidental in others (e.g. l4/2: 18 TP, 18 FC).

## 6. Run forensics (from the logs and the Colab backend log)
* 12 h cluster 2026-10-25 21:22 → 09:45: vap-a100-deep (A100-80GB high-RAM, 6 trials), vap-l4-context (L4, 35 trials),
  vap-t4-edge (T4 high-RAM, 72 trials) completed and were downloaded; vap-a100-pareto and vap-l4-transfer died in the
  first minute ("Connection was lost" on the exec preamble) and never ran a trial. Earlier worker-era runs (20:15–21:19)
  trained but returned no checkpoints (per-epoch 307 MB checkpoints with optimizer state → ~46 GB, tar never finished).
* Units: 5000.00 (10-23) → 4942.67 (10-25 19:48, 57 units non-practicum) → 4930.15 (21:19, worker era 12.5) →
  4809.08 (09:45, overnight 121.1). Whole campaign ≈ 133.6 units. Nothing has been running since 09:45; balance unchanged.
* All Colab sessions are stopped (`colab usage`: 0 active assignments; `colab sessions`: none).

## 7. Commands
```
PY=/home/mellio/workspace/projects/msds692-practicum/.venv/bin/python     # torch 2.12+cu128, duckdb, sklearn
cd /home/mellio/workspace/projects/msds696-practicum2/lab/eval_audit
$PY build_cache.py                 # 6 s causal windows for all 6718 pauses + engine split (1.6 s)
$PY eval_checkpoints.py            # all 113 checkpoints -> cache/probs.npz (6 min on the 5080)
$PY analyze.py                     # results/checkpoint_summary.md + checkpoint_metrics.csv
$PY baselines.py --proper          # B0-B6 with dialogue-grouped CV -> results/baselines_proper.json
$PY latency_tradeoff.py            # results/latency_tradeoff.md (timer / hybrid / iso-FIR / extension)
$PY retrain_split_test.py tiny mid # pause- vs dialogue-level splits, 2 seeds -> results/retrain_split_test.jsonl
$PY retrain_split_test.py tiny --proper --out=retrain_proper
$PY data_scaling.py                # 25/50/100 % learning curve -> results/data_scaling.jsonl
# leaderboard-comparable numbers (official harness, CPU ok):
#   git clone https://github.com/livekit/eot-bench && pip install -e .   (Apache-2.0)
#   eot-harness predict --path livekit/eot-bench-data --name all --split validation --adapter my_module:MyAdapter --output-dir output
#   eot-harness compute-metrics --predictions output/.../predictions.parquet --score-point 0.2 --output-dir metrics
```
Agent evidence (five audit lenses, 2026-10-26): `lab/eval_audit/agents/{training-pipeline-audit,dataset-semantics,
run-forensics,sweep-statistics,literature-baselines}/`. Their second-opinion verifiers did not run (session limit);
the claims used above were re-verified by the orchestrator: loss floor, EOT = 1.500 s, HF splits, README leaderboard,
text baseline 0.869, independent checkpoint re-scoring (agent: 0.73–0.75 / 0.69–0.70, harness: same).
