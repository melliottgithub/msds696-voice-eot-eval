# Should a Voice Agent Wait for Silence, or Listen to What You Said?

**Author:** Michael Elliott  
**Course:** MSDS 696 Practicum II (Fall 2026) · Regis University  
**Instructor:** Dr. Mike Busch  

## Bottom Line

**Do not build a custom audio-only turn-taking model.** On a controlled benchmark of **6,002 pauses across 2,400 turns (478 conversations, 6 languages)** held to a **5% false-cutoff limit**, my custom audio+timing model only cut wait time by **86 ms** (`1,014 ms` vs `1,100 ms` silence timer). An off-the-shelf word-based detector (`LiveKit v1`) cut wait time by **362 ms** (`738 ms`, paired 95% CI `302 to 487 ms`), winning across all 6 languages. Use the off-the-shelf word-based detector and verify it on real phone calls before switching everyone over.

```
LiveKit eot-bench (6,002 pauses, 2,400 turns, 478 dialogues, 6 languages)
        |
        v
[1] Causal Feature Extraction (t <= 0.200s onset, 0.5s ASR lag, 0 NaNs)
        |
        +---> Acoustic+Timing GBM (435 feats) ---> 1,014 ms (+86 ms vs timer, AUC 0.773)
        +---> 4-Layer Audio Transformer (3.2M) --> AUC 0.735 (3-seed mean)
        +---> Audio+Words Fusion GBM ------------>   949 ms (+151 ms vs timer)
        +---> LiveKit v1 (word-based) ----------->   738 ms (+362 ms vs timer, 95% CI 302-487 ms)
        |
        v
[2] Verification Gate: verify_official.py (62/62 runs < 1e-6) + verify_numbers.py (JSON assert)
```

---

## Quick Verification (Runs in < 1 Second)

Every number in the final presentation deck is locked to `results/step12_results.json` and `results/paired_gap_results.json`:

```bash
python3 verify_numbers.py
```

---

## The Eight Defensible Analysis Checks (MSDS 696 Rubric, 200 pts)

### 1. Problem Framing & Relevance (25 pts)
Voice AI engineers deploying phone agents must choose between fixed silence timers (dead air after every sentence) and predictive turn-taking (risk of talking over the caller). The operational question is specific and decision-oriented: **at a fixed 5% false-interruption ceiling, does building a custom causal audio model beat a simple silence timer enough to justify engineering cost, or should teams deploy an off-the-shelf word-based detector instead?** The framing stayed consistent from Week 1 through Week 8.

### 2. Data Appropriateness & Prep (25 pts)
* **Dataset:** Public `LiveKit eot-bench` benchmark (`6,002` pauses, `2,400` turns, `478` dialogues across 6 languages: English, Spanish, French, German, Italian, Portuguese; `0` NaNs).
* **Preparation & leakage controls:**
  * Clamped acoustic features strictly to `t <= 0.200 s` into the pause (`analysis/acoustic_feats.py`) after Week 3 revealed that unmasked full-pause duration leaked clip truncation (`1.500 s`), inflating apparent AUC to `0.921`.
  * Enforced the benchmark's `0.5 s` streaming ASR lag (`analysis/text_feats.py`) after Week 2 showed zero-delay transcripts leaked future words (`0.887` vs audited `0.763` AUC).
  * Grouped all cross-validation splits by dialogue ID (`analysis/groups.py`) so no conversation leaks across train and test folds.
* **Named limits:** Clean benchmark audio (not noisy cell calls), word-based detection assumes accurate live transcription, and the benchmark author (`LiveKit`) also built `LiveKit v1` (we independently reproduced 62/62 runs using the public scorer).

### 3. Methodology Rigor & Justification (25 pts)
All four approaches were scored on the exact same held-out pauses and public scoring harness (`analysis/official.py`, `analysis/step12.py`):
1. **Fixed Silence Timer (baseline):** `1,100 ms` wait at 5% false cutoffs.
2. **Acoustic + Timing `HistGradientBoostingClassifier`** (`analysis/fit_models.py`): 430 causal acoustic features + 5 timing features; regularized hyperparameters (`max_iter=300`, `lr=0.05`, `max_leaf_nodes=15`, `l2=1.0`, `min_leaf=30`) chosen to prevent overfitting on 478 dialogues. Result: `1,014 ms` (`+86 ms` saved, `0.773 AUC`).
3. **4-Layer Causal Audio Transformer (`mid_c20_asym`, 3-seed mean)** (`analysis/cv_audio.py`): `d=256`, `L=4`, `3.2M` parameters trained with `AsymmetricTurnTakingLoss (w=3.0)` to penalize premature cutoffs. Result: `0.735 AUC`.
4. **Feature-Level Fusion GBM (Acoustic + Timing + Text):** `949 ms` (`+151 ms` saved).
5. **Hosted Word-Based Detector (`LiveKit v1`):** `738 ms` (`+362 ms` saved).

### 4. Defensibility of Conclusions (25 pts)
Conclusions follow directly from a negative result on my own custom audio model (`+86 ms`) versus the off-the-shelf word-based detector (`+362 ms`, winning across all 6 languages from Portuguese `~300 ms` to English `~1,060 ms`). Early unverified Week 4 claims (Tree SHAP 15-feature pruning and simulated random-draw numbers) were audited, formally rejected, and withdrawn (`results/AUDIT_REPORT.md` and `deliverables/MSDS696_Week8_Term_Reflection_Michael_Elliott.md`).

### 5. Reproducibility & Code (25 pts)
* `analysis/verify_official.py` reproduces **62 of 62** published LiveKit benchmark runs to `< 1e-6`.
* `analysis/causality_checks.py` verifies zero future lookahead and label-shuffle sanity (`~0.50 AUC`, saved in `results/causality_checks.json`).
* `verify_numbers.py` and `deliverables/build_week8.py` programmatically load and `assert` every number on every slide directly from `results/step12_results.json` and `results/paired_gap_results.json`.

### 6. Ambition Delivered (25 pts)
The delivered project matches the full 6-week scope approved in Week 1: end-to-end causal audio feature extraction (430 acoustic + 5 timing features), multi-seed GPU training of a 3.2M-parameter causal Audio Transformer, grouped-CV tree and multimodal fusion models, full 6-language evaluation across 6,002 pauses, formal causality/leakage audits, and paired dialogue-level bootstrap inference. We intentionally stopped short of shipping a custom LiveKit audio plugin (the Week 1 Stretch goal) because the empirical evidence proved building a custom audio model is the wrong engineering decision.

### 7. Statistics & Validity (25 pts)
* **Statistical Test & Interval (Proposal Follow-Through):** Week 1 proposed a paired Wilcoxon test plus 95% bootstrap CI. In implementation (`analysis/compute_paired_gap.py`), we used a **paired dialogue-level bootstrap** (`2,000` resamples of all `478` dialogues, `seed=0`) rather than pause-level Wilcoxon, because pauses within the same conversation are correlated and the operating metric is wait-time at a calibrated 5% (and 10%) false-cutoff frontier.
  * **5% false cutoffs:** `+362 ms` saved (`95% CI: 302 to 487 ms`).
  * **10% false cutoffs:** `+462 ms` saved (`95% CI: 361 to 511 ms`).
* **The Four Proposal Questions Answered in Code:**
  1. **Label definition:** `EOT = 1` when the speaker finishes their turn and yields the floor; `HOLD = 0` when the speaker resumes after a mid-turn pause.
  2. **Negatives definition:** Natural within-turn pauses (`>= 100 ms`) where the speaker hesitates or breathes before continuing (`analysis/protocol.py`).
  3. **Features at decision time:** Strictly causal audio up to `t <= 0.200 s` into the pause (`analysis/acoustic_feats.py`) and transcripts delayed by `0.5 s` (`analysis/text_feats.py`); verified by `analysis/causality_checks.py`.
  4. **Sampling frame:** `6,002` pauses across `2,400` turns and `478` human-to-agent dialogues in 6 languages from `LiveKit eot-bench`.

### 8. "New to Me" Technique & Curricular Coverage Map (25 pts)
* **New to Me — Causal Voice Activity Prediction (VAP) / Streaming Turn-Taking Architecture:** Modeled 50 Hz frame-level turn completion with a causal 4-layer Audio Transformer (`mid_c20_asym`, asymmetric cutoff penalty `w=3.0`) under strict onset-horizon masking (`t <= 0.200 s`), then tested whether neural audio representations beat tabular prosody (`HistGradientBoosting`) or lexical turn detection (`LiveKit v1`).
* **Curricular Coverage Map (Week 1 Proposal -> Repo Evidence):**

| Course | Where It Shows Up in This Repository (or Honest Gap) |
|---|---|
| **MSDS 600** Intro to Data Science | Waveform ingestion, pause-duration EDA, and data integrity checks (0 NaNs across 6,002 pauses) in `analysis/common.py` and `analysis/protocol.py`. |
| **MSDS 610** Data Engineering | Reproducible DuckDB/Parquet staging, feature caching, and JSON-locked build pipelines (`analysis/acoustic_feats.py`, `deliverables/build_week8.py`). |
| **MSDS 640** Ethics / Privacy | Used public `LiveKit eot-bench` data with zero biometric voiceprint harvesting; evaluated fairness across all 6 languages (`results/step12_results.json`) and disclosed benchmark-author conflict of interest. |
| **MSDS 650** Data Analytics | Diagnostic prosodic feature engineering (F0 pitch, energy contours, 430 acoustic + 5 timing features) and latency-vs-cutoff frontier analysis (`analysis/latency_tradeoff.py`). |
| **MSDS 660** Experimental Design | Paired dialogue-level bootstrap (`2,000` resamples of `478` dialogues, `analysis/compute_paired_gap.py`), label-shuffle null checks (`~0.50 AUC`), and strict leakage audits (`analysis/causality_checks.py`). |
| **MSCC 697** Research Methods | Independent verification of 62/62 published benchmark runs (`analysis/verify_official.py`) and formal withdrawal of unverified Week 4 claims (`results/AUDIT_REPORT.md`). |
| **MSDS 680** Machine Learning | Regularized `HistGradientBoostingClassifier` and feature-level multimodal fusion with dialogue-grouped CV (`analysis/fit_models.py`, `analysis/baselines.py`). |
| **MSDS 682** Text Analytics / NLP | Streaming ASR lag-enforced (`0.5 s`) lexical feature extraction and comparison against word-based `LiveKit v1` (`analysis/text_feats.py`). |
| **MSDS 684** Deep Learning | 4-layer causal Audio Transformer (`d=256, L=4, 3.2M` params, asymmetric turn-taking loss, 3-seed evaluation, `analysis/cv_audio.py`). |
| **MSDS 670** Data Visualization | Executive latency-vs-cutoff trade-off and per-language comparison charts (`figures/fig1.png`, `figures/fig2.png`) and claim-driven deck (`deliverables/MSDS696_Final_Presentation_Michael_Elliott.pdf`). |

*Honest scope note:* Week 1 mentioned testing additional private Zoom/WebRTC recordings and shipping an open-source LiveKit plugin as a Stretch goal. The core comparative evaluation was completed on the full 6-language `LiveKit eot-bench` dataset; we intentionally did not build the custom audio plugin because the data showed custom audio (`+86 ms`) is not worth building over the off-the-shelf word-based detector (`+362 ms`), and recommended validating `LiveKit v1` on live calls next.

---

## Repository Structure

* `verify_numbers.py` — 1-second assertion script checking all presented metrics against `results/*.json`
* `analysis/` — Core causal feature extraction, modeling, official scorer verification, and paired bootstrap scripts
* `results/` — Locked JSON outputs and audit reports (`step12_results.json`, `paired_gap_results.json`, `causality_checks.json`, `STEP12_tables.md`, `AUDIT_REPORT.md`)
* `figures/` — Final presentation charts (`fig1.png`, `fig2.png`)
* `deliverables/` — Final presentation PDF, JSON-locked slide builder (`build_week8.py`), and Week 8 LLM Term Reflection (PDF & Markdown)
