# Steps 1 and 2: every row scored by LiveKit's own code

Group A: common span set of 6002 pauses from 2400 turns (all six languages), decision at the 0.2 s score point for every row. Intervals: 95 % dialogue-level bootstrap (2000 resamples pooled, 500 per language), same resamples for every row, so differences are paired.

## A. Onset decision (0.2 s score point), pooled, all six languages

| model | kind | FC @ 300 ms | FC @ 600 ms | latency @ 5 % FC (ms) | latency @ 10 % FC (ms) | AUC | AP | note |
|---|---|---|---|---|---|---|---|---|
| silence timer (LiveKit grid) | baseline | 56.7% [54.2, 59.3] | 20.8% [18.6, 23.1] | 1100 [1000, 1200] | 900 [800, 900] | n/a | n/a | no model; LiveKit's VAD grid |
| SmartTurn v3.2 (audio, 8M) | published | 40.1% [36.8, 43.0] | 15.0% [13.2, 16.8] | 990 [894, 1047] | 741 [684, 792] | 0.795 [0.780, 0.809] | 0.692 [0.666, 0.719] | zero-shot: trained elsewhere; committed predictions at 0.2 s |
| LiveKit v1-mini (text) | published | 29.5% [26.6, 31.9] | 13.0% [11.2, 14.6] | 985 [882, 1047] | 715 [644, 764] | 0.854 [0.840, 0.866] | 0.768 [0.742, 0.793] | zero-shot: trained elsewhere; committed predictions at 0.2 s |
| LiveKit v1 (text, hosted) | published | 14.9% [13.0, 16.7] | 7.0% [5.8, 8.0] | 738 [658, 814] | 439 [389, 501] | 0.940 [0.933, 0.947] | 0.897 [0.883, 0.911] | zero-shot: trained elsewhere; committed predictions at 0.2 s |
| ultraVAD | published | 37.3% [34.6, 39.7] | 15.0% [13.1, 16.6] | 959 [878, 1032] | 728 [679, 772] | 0.809 [0.798, 0.820] | 0.716 [0.693, 0.738] | zero-shot: trained elsewhere; committed predictions at 0.2 s |
| audio transformer (mid_c20_asym, 3-seed mean) | ours | 51.2% [46.1, 53.9] | 18.7% [16.6, 20.9] | 1066 [963, 1156] | 783 [735, 845] | 0.735 [0.718, 0.751] | 0.617 [0.587, 0.648] | in-domain: trained on the other four folds |
| audio transformer (mid_c20_asym, seed 0 only) | ours | 51.2% [45.6, 53.8] | 19.1% [16.9, 21.4] | 1066 [973, 1185] | 804 [739, 856] | 0.723 [0.706, 0.739] | 0.607 [0.577, 0.638] | in-domain, one model |
| acoustic GBM (430 causal stats) | ours | 45.9% [42.3, 48.6] | 17.7% [15.3, 19.3] | 1039 [935, 1098] | 754 [711, 808] | 0.765 [0.749, 0.780] | 0.670 [0.642, 0.699] |  |
| timing GBM (causal timing only) | ours | 56.7% [54.2, 59.2] | 20.8% [18.5, 22.8] | 1080 [990, 1164] | 815 [762, 862] | 0.622 [0.604, 0.639] | 0.524 [0.495, 0.556] |  |
| acoustic + timing GBM | ours | 44.9% [42.5, 48.3] | 16.9% [14.8, 18.7] | 1014 [930, 1079] | 750 [703, 801] | 0.773 [0.758, 0.788] | 0.688 [0.660, 0.715] |  |
| text LR (official visibility, ASR punctuation) | ours | 44.9% [41.8, 47.8] | 15.9% [14.0, 17.7] | 1005 [930, 1077] | 737 [688, 788] | 0.763 [0.749, 0.778] | 0.675 [0.645, 0.705] | uses ASR punctuation, which the offline ASR wrote with the whole utterance |
| text LR (official visibility, punctuation stripped) | ours | 47.8% [44.2, 50.3] | 16.7% [14.8, 18.6] | 1035 [943, 1096] | 757 [711, 813] | 0.733 [0.716, 0.749] | 0.632 [0.600, 0.663] |  |
| feature-level fusion GBM (acoustic + timing + text) | ours | 35.4% [32.7, 38.8] | 12.5% [10.8, 14.3] | 949 [873, 1035] | 673 [626, 739] | 0.833 [0.820, 0.845] | 0.762 [0.737, 0.786] |  |
| late fusion, parameter-free: acoustic+timing GBM + text LR | ours | 34.6% [32.4, 38.2] | 12.5% [10.7, 14.2] | 936 [856, 1002] | 677 [620, 737] | 0.839 [0.826, 0.850] | 0.774 [0.749, 0.797] | no fitted weights |
| late fusion, parameter-free: audio transformer + acoustic+timing GBM + text LR | ours | 34.9% [30.8, 37.1] | 12.6% [10.7, 14.0] | 931 [856, 999] | 682 [619, 732] | 0.844 [0.832, 0.855] | 0.779 [0.756, 0.802] | no fitted weights |
| late fusion, fitted stack: acoustic+timing GBM + text LR | ours | 34.3% [32.2, 37.6] | 12.6% [10.7, 14.2] | 932 [854, 999] | 672 [618, 736] | 0.838 [0.825, 0.849] | 0.772 [0.747, 0.795] | stack fitted on other folds; no gap vs parameter-free (causality_checks P4) |
| sweep checkpoint l4/19 (14.3M) | reference | 41.4% [38.1, 45.3] | 14.1% [12.5, 16.1] | 982 [909, 1071] | 711 [668, 772] | 0.811 [0.797, 0.824] | 0.735 [0.709, 0.760] | trained on ~80 % of these very rows: NOT held out |
| sweep checkpoint t4/19 (0.44M) | reference | 47.1% [40.9, 49.5] | 17.4% [15.4, 19.4] | 1049 [949, 1134] | 772 [723, 817] | 0.776 [0.760, 0.791] | 0.677 [0.648, 0.705] | trained on ~80 % of these very rows: NOT held out |
| sweep checkpoint a100/4 (38M) | reference | 45.7% [43.7, 52.1] | 18.5% [15.5, 19.9] | 1044 [962, 1142] | 770 [720, 819] | 0.751 [0.736, 0.765] | 0.664 [0.637, 0.691] | trained on ~80 % of these very rows: NOT held out |

## B. Streaming vendors under their OWN official rule (max over the pause). Point estimates, no CI, not comparable to A.

| model | FC @ 300 ms | FC @ 600 ms | latency @ 5 % FC (ms) | latency @ 10 % FC (ms) |
|---|---|---|---|---|
| Deepgram Flux | 17.2% | 8.8% | 917 | 546 |
| AssemblyAI | n/a | 14.5% | 965 | 727 |
| Soniox | n/a | 6.4% | 742 | 463 |
| Gradium | 53.2% | 12.8% | 888 | 663 |
| OpenAI Realtime semantic VAD | n/a | n/a | 1001 | 749 |
| VAP silent-agent | 50.4% | 18.1% | 1045 | 778 |

Their official AUCs (0.86 to 0.97, English, from LiveKit's published summaries) are max-over-pause numbers. A long silence alone gives about 0.92 AUC on this data (table E), so those AUCs mostly measure pause length. OpenAI's semantic VAD emits no score at 0.2 s (AUC exactly 0.5 at that point), which confirms it decides later.


## C. AUC per language (English should reproduce LiveKit's README)

| model | en | es | fr | de | it | pt |
|---|---|---|---|---|---|---|
| silence timer (LiveKit grid) | n/a | n/a | n/a | n/a | n/a | n/a |
| SmartTurn v3.2 (audio, 8M) | 0.845 [0.819, 0.870] | 0.776 [0.730, 0.811] | 0.814 [0.780, 0.842] | 0.810 [0.766, 0.842] | 0.763 [0.722, 0.804] | 0.783 [0.748, 0.819] |
| LiveKit v1-mini (text) | 0.890 [0.869, 0.911] | 0.885 [0.862, 0.908] | 0.887 [0.859, 0.914] | 0.873 [0.851, 0.892] | 0.813 [0.779, 0.851] | 0.790 [0.752, 0.836] |
| LiveKit v1 (text, hosted) | 0.969 [0.959, 0.977] | 0.943 [0.927, 0.958] | 0.938 [0.917, 0.956] | 0.944 [0.923, 0.962] | 0.924 [0.908, 0.942] | 0.913 [0.894, 0.931] |
| ultraVAD | 0.884 [0.863, 0.903] | 0.810 [0.787, 0.832] | 0.824 [0.796, 0.850] | 0.807 [0.778, 0.833] | 0.759 [0.728, 0.792] | 0.752 [0.720, 0.784] |
| audio transformer (mid_c20_asym, 3-seed mean) | 0.713 [0.673, 0.750] | 0.747 [0.707, 0.788] | 0.786 [0.754, 0.822] | 0.727 [0.693, 0.760] | 0.769 [0.737, 0.799] | 0.676 [0.625, 0.722] |
| acoustic + timing GBM | 0.767 [0.736, 0.795] | 0.792 [0.762, 0.824] | 0.801 [0.759, 0.838] | 0.786 [0.751, 0.813] | 0.787 [0.754, 0.818] | 0.688 [0.633, 0.744] |
| text LR (official visibility, ASR punctuation) | 0.740 [0.705, 0.772] | 0.755 [0.715, 0.796] | 0.782 [0.755, 0.807] | 0.783 [0.742, 0.814] | 0.731 [0.693, 0.770] | 0.774 [0.736, 0.806] |
| feature-level fusion GBM (acoustic + timing + text) | 0.768 [0.738, 0.796] | 0.838 [0.809, 0.872] | 0.860 [0.833, 0.886] | 0.855 [0.827, 0.881] | 0.840 [0.812, 0.869] | 0.825 [0.786, 0.858] |

## C. FC @ 600 ms per language (English should reproduce LiveKit's README)

| model | en | es | fr | de | it | pt |
|---|---|---|---|---|---|---|
| silence timer (LiveKit grid) | 21.7% [15.7, 28.1] | 24.5% [18.8, 30.8] | 18.5% [14.4, 22.3] | 21.5% [15.2, 28.1] | 20.6% [14.3, 26.3] | 17.8% [14.6, 20.9] |
| SmartTurn v3.2 (audio, 8M) | 14.8% [10.0, 18.6] | 17.3% [11.8, 21.9] | 10.6% [7.4, 13.5] | 14.2% [9.4, 18.4] | 15.2% [9.6, 20.5] | 13.1% [9.9, 15.9] |
| LiveKit v1-mini (text) | 12.1% [8.0, 16.2] | 12.2% [8.9, 15.3] | 8.4% [4.9, 11.6] | 10.7% [6.8, 13.9] | 14.8% [9.4, 19.4] | 14.4% [10.6, 17.5] |
| LiveKit v1 (text, hosted) | 4.5% [2.5, 6.3] | 6.0% [3.7, 7.7] | 5.4% [3.3, 7.1] | 5.7% [3.1, 8.0] | 7.9% [4.0, 10.5] | 7.3% [4.9, 9.0] |
| ultraVAD | 11.9% [7.9, 15.4] | 17.6% [13.0, 20.8] | 10.8% [7.7, 13.3] | 14.9% [10.1, 18.1] | 15.5% [9.5, 21.1] | 14.5% [11.5, 17.3] |
| audio transformer (mid_c20_asym, 3-seed mean) | 20.9% [14.0, 26.4] | 22.0% [16.1, 26.9] | 12.7% [9.7, 17.3] | 18.5% [12.8, 23.4] | 15.2% [11.0, 19.0] | 17.6% [14.1, 20.2] |
| acoustic + timing GBM | 17.9% [12.8, 22.3] | 19.6% [14.8, 23.9] | 12.7% [9.3, 16.4] | 13.2% [9.8, 17.8] | 12.2% [8.5, 15.9] | 17.8% [13.9, 20.6] |
| text LR (official visibility, ASR punctuation) | 17.2% [12.5, 21.4] | 18.9% [13.3, 23.1] | 12.5% [9.4, 15.2] | 13.7% [8.9, 17.7] | 16.4% [10.3, 20.5] | 13.6% [9.7, 16.5] |
| feature-level fusion GBM (acoustic + timing + text) | 17.4% [12.7, 22.4] | 15.0% [10.8, 18.9] | 8.8% [6.0, 12.2] | 9.5% [6.3, 13.5] | 10.9% [6.7, 13.8] | 10.5% [7.2, 14.0] |

## C. latency @ 10 % FC (ms) per language (English should reproduce LiveKit's README)

| model | en | es | fr | de | it | pt |
|---|---|---|---|---|---|---|
| silence timer (LiveKit grid) | 1000 [800, 1300] | 1000 [900, 1100] | 800 [700, 900] | 800 [700, 1000] | 900 [700, 1000] | 800 [700, 900] |
| SmartTurn v3.2 (audio, 8M) | 739 [599, 865] | 769 [655, 900] | 608 [533, 692] | 706 [581, 829] | 746 [589, 900] | 668 [598, 716] |
| LiveKit v1-mini (text) | 698 [492, 869] | 667 [569, 764] | 541 [412, 647] | 618 [483, 768] | 744 [565, 876] | 700 [614, 739] |
| LiveKit v1 (text, hosted) | 295 [237, 405] | 438 [336, 508] | 376 [272, 455] | 350 [249, 498] | 494 [346, 632] | 482 [408, 562] |
| ultraVAD | 663 [537, 782] | 764 [663, 864] | 613 [546, 683] | 703 [606, 796] | 729 [580, 838] | 679 [633, 730] |
| audio transformer (mid_c20_asym, 3-seed mean) | 903 [703, 1191] | 880 [722, 1014] | 660 [594, 748] | 782 [682, 904] | 704 [624, 821] | 727 [660, 785] |
| acoustic + timing GBM | 852 [661, 1025] | 814 [687, 887] | 669 [583, 761] | 697 [598, 837] | 679 [559, 801] | 716 [666, 765] |
| text LR (official visibility, ASR punctuation) | 820 [659, 953] | 812 [681, 941] | 661 [579, 713] | 673 [574, 762] | 730 [609, 883] | 658 [599, 704] |
| feature-level fusion GBM (acoustic + timing + text) | 830 [659, 1077] | 766 [633, 860] | 560 [506, 666] | 586 [495, 758] | 620 [507, 739] | 607 [543, 683] |

## D. Paired differences (A minus B). Negative FC or latency means A is better.

| A | B | what it asks | dAUC [95 % CI] | dFC@600 pp [95 % CI] | dlatency@10 % ms [95 % CI] | P(A better): AUC / FC@600 / latency |
|---|---|---|---|---|---|---|
| feature-level fusion GBM (acoustic + timing + text) | acoustic + timing GBM | what the text adds to the in-domain audio+timing GBM | +0.060 [+0.050, +0.069] | -4.2 [-5.5, -3.0] | -71 [-99, -44] | 1.00 / 1.00 / 1.00 |
| late fusion, parameter-free: acoustic+timing GBM + text LR | acoustic + timing GBM | parameter-free late fusion vs audio+timing alone | +0.066 [+0.056, +0.075] | -4.3 [-5.5, -3.2] | -73 [-98, -48] | 1.00 / 1.00 / 1.00 |
| late fusion, parameter-free: audio transformer + acoustic+timing GBM + text LR | late fusion, parameter-free: acoustic+timing GBM + text LR | adding the audio transformer to text + GBM | +0.005 [+0.004, +0.007] | -0.1 [-0.6, +0.5] | -1 [-17, +15] | 1.00 / 0.61 / 0.51 |
| audio transformer (mid_c20_asym, 3-seed mean) | acoustic + timing GBM | transformer vs GBM on the same audio | -0.038 [-0.055, -0.022] | +2.0 [+0.6, +3.4] | +41 [+16, +67] | 0.00 / 0.00 / 0.00 |
| text LR (official visibility, ASR punctuation) | text LR (official visibility, punctuation stripped) | value of ASR punctuation (offline-ASR caveat) | +0.030 [+0.022, +0.038] | -0.9 [-1.9, -0.1] | -23 [-43, -4] | 1.00 / 0.98 / 0.99 |
| audio transformer (mid_c20_asym, 3-seed mean) | SmartTurn v3.2 (audio, 8M) | in-domain transformer vs zero-shot SmartTurn (NOT like-for-like) | -0.060 [-0.081, -0.041] | +3.7 [+2.2, +5.2] | +53 [+26, +81] | 0.00 / 0.00 / 0.00 |
| feature-level fusion GBM (acoustic + timing + text) | SmartTurn v3.2 (audio, 8M) | in-domain fusion vs zero-shot SmartTurn (NOT like-for-like) | +0.038 [+0.021, +0.055] | -2.5 [-4.0, -0.9] | -58 [-95, -22] | 1.00 / 1.00 / 1.00 |
| feature-level fusion GBM (acoustic + timing + text) | LiveKit v1 (text, hosted) | in-domain fusion vs zero-shot LiveKit v1 (NOT like-for-like) | -0.107 [-0.119, -0.096] | +5.6 [+4.2, +7.2] | +236 [+182, +292] | 0.00 / 0.00 / 0.00 |
| LiveKit v1-mini (text) | SmartTurn v3.2 (audio, 8M) | two published zero-shot models | +0.059 [+0.043, +0.073] | -2.1 [-3.3, -0.9] | -29 [-62, +3] | 1.00 / 1.00 / 0.96 |

## E. Pause length alone (the cutting artifact), for scale

AUC of the true pause length for EOT vs HOLD over the same spans: 0.921. This is not available at decision time; it is shown only to explain why max-over-pause AUCs are inflated.


## F. Audio config choice. The primary config was picked on INNER validation only; test folds were not used.

| config | inner-validation AUROC (used to pick) | OOF AUROC, 3-seed mean (not used) | single-seed OOF AUROC, min to max |
|---|---|---|---|
| mid_c20_asym (primary) | 0.7399 | 0.7376 | 0.6968 to 0.7264 |
| tiny_c15_asym | 0.7267 | 0.7171 | 0.6797 to 0.7105 |
| tiny_c20_asym | 0.7332 | 0.7153 | 0.6802 to 0.7081 |
| tiny_c20_bce | 0.7325 | 0.7219 | 0.6820 to 0.7089 |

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
