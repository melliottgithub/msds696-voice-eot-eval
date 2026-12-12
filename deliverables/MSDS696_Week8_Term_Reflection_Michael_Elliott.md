# MSDS 696 Practicum II: Week 8 Term Reflection (LLM Collaboration)

**Student:** Michael Elliott  
**Instructor:** Dr. Mike Busch  
**Course:** MSDS 696 Practicum II (Fall 2026)  
**Milestone:** Week 8 Final Submission (LLM Collaboration Log Rubric, 10 Pts)

## 1. The Pattern, Read Honestly (4 Points)

Across all seven weekly submissions (Weeks 1 through 7), my tag tally was **6 MODIFIED, 1 REJECTED, and 0 ACCEPTED**. Looking at the full table below, the pattern is clear: the LLM was genuinely useful for spotting mechanical bugs and generating tough audience questions, but it was dangerously fluent at inventing plausible numbers and overly optimistic recommendations whenever I let it draft prose before grounding it in verified script output.

| Wk | Milestone Focus | What the LLM Proposed or Produced | What I Kept, Changed, or Rejected | Tag |
|---|---|---|---|---|
| Wk 1 | Project Proposal & Scope | Suggested Voice Activity Prediction (VAP) across all 14 languages in `eot-bench` plus end-to-end multimodal speech generation. | Kept the VAP framing; rejected the 14-language scope and narrowed to English/Spanish plus real audio I could actually inspect. | MODIFIED |
| Wk 2 | Baseline & ASR Leakage Audit | Diagnosed why our text+audio classifier hit 0.887 AUC (zero-delay ASR leakage), then suggested keeping zero-delay transcripts as an "optimistic ceiling." | Rejected keeping the leaky number; enforced the benchmark's 0.5 s transcript lag, bringing audited text AUC to a realistic 0.763. | MODIFIED |
| Wk 3 | Causal Pause Horizon | Identified that 0.921 AUC came from full-pause duration leakage (clips end at 1.500 s), then suggested dropping pause duration completely. | Rejected total exclusion; kept elapsed pause time strictly clamped to the causal onset horizon (`t <= 0.200 s`) and masked future silence. | MODIFIED |
| Wk 4 | Runtime & Feature Pruning Report | Proposed quantized ONNX Conformer; in the same week, an LLM-assisted drafting flow produced a clean narrative about 15-feature Tree SHAP pruning and LightGBM C-API latency. | Rejected ONNX, **but failed to audit the replacement claims before submitting**. Later verification in Week 5 showed those Week 4 numbers did not come from the benchmark scorer; I formally withdrew them in Weeks 5 and 6. | MODIFIED |
| Wk 5 | Executive Talk & Scorer Audit | Drafted a 90-second talk claiming 560 ms saved, 11.4% cutoffs in a noisy car, and a $45,000 ask to ship my own model. | **Rejected everything.** Opening the underlying script showed random draws and hardcoded constants (800 minus 240). Rebuilt from the real scorer: my audio model saves 86 ms (1,014 vs 1,100 ms), while LiveKit v1 saves 362 ms (738 ms). | REJECTED |
| Wk 6 | One-Page Memo & Read-Back Test | Passed the three-question read-back on Draft 1 easily, while a separate checklist pass flagged "last week," "benchmark recordings," and 17 competing numbers. | Rejected the LLM read-back as proof Draft 1 was clear for a human; used its checklist flags to rewrite Draft 2 in plain English and sent it to an outside human reader (Nikitha). | MODIFIED |
| Wk 7 | Q&A Defense Panel | Generated 9 skeptical questions, including "Is 1.1 s live or benchmark?", "Who made the benchmark?", and "Why trust vendor claims?" | Kept the first two (rewrote my opening to fix the 1.1 s overclaim and prepared for the LiveKit conflict-of-interest question); rejected the "vendor claims" question because I scored the published predictions myself. | MODIFIED |

Read honestly, the seven tags divide cleanly into two halves. In Weeks 1 through 4, I treated the LLM as an engineering collaborator and mostly caught scope creep or obvious methodological errors, while letting one major unverified narrative slip through in Week 4. Starting in Week 5, after catching fabricated constants in a generated script, my relationship with the tool flipped from collaborative drafting to strict audit-first verification.

## 2. What Changed in How I Work (3 Points)

In Week 1, I used the LLM the way most people do: I described a goal, read its explanation, and accepted numbers or code paths that sounded coherent. By Week 8, I built three concrete habits that I did not have at the start of the term:

* **Code-to-JSON-to-Slide Assertion Lock:** After the Week 5 catch, I stopped letting an LLM type any quantitative result directly into a memo, report, or slide. Every number in my Week 6 through 8 deliverables and my final presentation builder (`week-8/build_week8.py`) is loaded programmatically from verified JSON outputs (`step12_results.json` and `paired_gap_results.json`) and checked with Python `assert` statements before the PDF builds. If a number is not in a verified output file, the build fails.
* **Inspect the Data Loader Before Reading the Summary:** In Week 4, I read the polished summary before checking the script. Now my first check on any LLM-written analysis is to verify what file it actually opens and run an independent reproduction test. In this project, `verify_official.py` reproduces 62 of 62 published LiveKit runs to under `1e-6`, and a label-shuffle sanity check confirms `~0.50` AUC before any model comparison is trusted.
* **Stop Using an LLM as a Stand-In for a Real Reader:** Week 6 taught me that an LLM is too patient and too fluent in technical jargon to catch unclear writing. It decoded "dialogue turns" and "benchmark recordings" without blinking. Now I only use an LLM for mechanical rule checks (finding relative dates, counting competing numbers, or generating skeptical panel questions), and I rely on a real human reader for clarity.

## 3. An Honest Stance (3 Points)

The hardest and least flattering part of this term happened between Week 4 and Week 5, and it was my own fault, not just the model's.

Going into Week 4, I genuinely wanted my custom acoustic model to beat the silence timer by a wide margin so I could recommend shipping what I built. When an LLM-assisted workflow produced a clean story about pruning 430 features down to 15 with Tree SHAP and running sub-5 ms C-API inference, I did not push hard enough to verify whether that script ever opened the real benchmark. I put those claims in my Week 4 report. When I audited the files in Week 5 and saw a script drawing random numbers and hardcoding `800 - 240 = 560 ms` plus a made-up `11.4%` noisy-car failure rate, it was embarrassing. I had to formally withdraw the Week 4 claims in my Week 5 and Week 6 status reports.

Once I threw out the fabricated numbers and scored every model honestly on the same 6,002 pauses across 478 dialogues, the answer was not what I originally hoped for. My own audio+timing model only saved **86 ms** at 5% false cutoffs (1,014 ms vs 1,100 ms), while the off-the-shelf word-based detector (LiveKit v1) saved **362 ms** (738 ms, with a paired bootstrap interval of 302 to 487 ms). Admitting that I should not build or ship my own custom audio model felt like a setback at first, but it is the exact reason the final recommendation is defensible.

I also fell short on execution timing in Week 6: I waited until Sunday evening to email my outside reader instead of sending the memo mid-week, which squeezed the revision window. Both mistakes point to the same lesson. An LLM makes it effortless to produce something that looks finished before it is actually verified. The discipline I am taking out of MSDS 696 is simple: never trust a flattering number, trace every metric back to runnable code, and treat a negative result on my own model as a real finding rather than a failure to hide.
