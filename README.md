# Should a Voice Agent Wait for Silence, or Listen to What You Said?

**Author:** Michael Elliott  
**Course:** MSDS 696 Practicum II (Fall 2026) · Regis University  
**Instructor:** Dr. Mike Busch  

## Bottom Line

**Do not build a custom audio-only turn-taking model.** On a controlled benchmark of **6,002 pauses across 2,400 turns (478 conversations, 6 languages)** held to a **5% false-cutoff limit**, my custom audio+timing model only cut wait time by **86 ms** (`1,014 ms` vs `1,100 ms` silence timer). An off-the-shelf word-based detector (`LiveKit v1`) cut wait time by **362 ms** (`738 ms`, paired 95% CI `302 to 487 ms`), winning across all 6 languages. Use the off-the-shelf word-based detector and verify it on real phone calls before switching everyone over.

```
LiveKit eot-bench (6,002 pauses, 478 dialogues, 6 languages)
        |
        v
[1] Causal Feature Extraction (t <= 0.200s onset, 0.5s ASR lag, 0 NaNs)
        |
        +---> Acoustic+Timing GBM (435 feats) ---> 1,014 ms (+86 ms vs timer, AUC 0.773)
        +---> 4-Layer Audio Transformer (3.2M) --> AUC 0.735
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

## The Five Defensible Analysis Checks

| # | Rubric Check | Summary & Where to Verify |
|---|---|---|
| 1 | **Problem Framing & Relevance** | Voice AI engineers deploying phone agents must choose between fixed silence timers (dead air) and predictive turn-taking (risk of cutting callers off). The operational question is concrete: at a fixed 5% false-interruption ceiling, does building a custom audio model beat a simple timer enough to justify engineering cost, or should teams use an off-the-shelf word-based detector? |
| 2 | **Data Appropriateness & Prep** | Public `LiveKit eot-bench` dataset (6,002 pauses, 2,400 turns, 478 dialogues, 6 languages: EN, ES, FR, DE, IT, PT; 0 NaNs). Strict causal prep: acoustic features clamped to `t <= 0.200 s` into the pause (`analysis/acoustic_feats.py`), streaming transcript lag enforced at `0.5 s` (`analysis/text_feats.py`), and dialogue-grouped cross-validation (`analysis/groups.py`) so no conversation leaks across train/test splits. Key limits named upfront: clean benchmark audio (not noisy cell calls), text detector assumes accurate live transcription, and benchmark author built `LiveKit v1`. |
| 3 | **Methodology Rigor & Justification** | Compared 4 distinct approaches on the exact same scorer (`analysis/official.py`, `analysis/step12.py`): (a) fixed silence timer baseline, (b) `HistGradientBoostingClassifier` (`max_iter=300, lr=0.05, max_leaf_nodes=15, l2=1.0, min_leaf=30`) on 430 acoustic + 5 timing features (`analysis/fit_models.py`), (c) 4-layer causal Audio Transformer (`d=256, L=4, 3.2M params`, `AsymmetricTurnTakingLoss w=3.0`, 3-seed mean), and (d) hosted word-based `LiveKit v1`. Uncertainty estimated via **paired dialogue-level bootstrap** (2,000 resamples of 478 dialogues, seed=0, `analysis/compute_paired_gap.py`) so correlated turns within a call are resampled together. |
| 4 | **Defensibility of Conclusions** | Conclusions follow directly from the negative result on my own custom audio model (`+86 ms` gain) vs. the word-based detector (`+362 ms`, 95% CI `302 to 487 ms` at 5% cutoffs; `+462 ms`, 95% CI `361 to 511 ms` at 10% cutoffs; positive across all 6 languages from Portuguese `~300 ms` to English `~1,060 ms`). Early unverified Week 4 numbers were formally audited, rejected, and withdrawn (`results/AUDIT_REPORT.md` and `deliverables/MSDS696_Week8_Term_Reflection_Michael_Elliott.md`). |
| 5 | **Reproducibility & Code** | `analysis/verify_official.py` reproduces **62 of 62** published LiveKit runs to `< 1e-6`. `analysis/causality_checks.py` confirms label-shuffle AUC `~0.50` (`results/causality_checks.json`). `deliverables/build_week8.py` asserts every presentation metric directly against `results/*.json` before generating the deck. |

---

## Repository Structure

* `verify_numbers.py` — 1-second assertion script checking all presented metrics against `results/*.json`
* `analysis/` — Core causal feature extraction, modeling, official scorer verification, and paired bootstrap scripts
  * `verify_official.py` — Verifies 62/62 published LiveKit benchmark runs to `< 1e-6`
  * `causality_checks.py` — Zero-leakage and label-shuffle (`~0.50` AUC) verification
  * `acoustic_feats.py`, `text_feats.py`, `fit_models.py`, `cv_audio.py` — Causal feature extraction and grouped CV models
  * `step12.py`, `compute_paired_gap.py` — Full benchmark table and paired dialogue bootstrap (2,000 draws)
* `results/` — Locked JSON outputs and audit reports (`step12_results.json`, `paired_gap_results.json`, `causality_checks.json`, `STEP12_tables.md`, `AUDIT_REPORT.md`)
* `figures/` — Final presentation charts (`fig1.png`, `fig2.png`)
* `deliverables/` — Final presentation PDF, JSON-locked slide builder (`build_week8.py`), and Week 8 LLM Term Reflection (PDF & Markdown)
