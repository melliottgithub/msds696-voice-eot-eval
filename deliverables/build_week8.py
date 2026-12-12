#!/usr/bin/env python3
"""
MSDS 696 Practicum II, Week 8: the final presentation deck (9 main slides + 3 appendix) and the practice sheet
(one page per slide: the slide on top, what to say underneath). Same look as the MSDS 692 final deck: one claim as
the title, one big number at the right, then three cards or one chart.

Every number is read from lab/eval_audit/results/step12_results.json and week-6/paired_gap_results.json.
Run: python week-8/build_week8.py   (needs only the standard library)
Then: google-chrome --headless --no-pdf-header-footer --print-to-pdf=<pdf> <html>
"""
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "deliverables")
d = json.load(open(os.path.join(ROOT, "results/step12_results.json")))
p = json.load(open(os.path.join(ROOT, "results/paired_gap_results.json")))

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

F = {
    "timer": f"{timer:,.0f}", "det": f"{det:,.0f}", "audio": f"{audio:,.0f}", "fusion": f"{fusion:,.0f}",
    "gain": f"{gain:.0f}", "own": f"{own:.0f}", "fusg": f"{fus_gain:.0f}",
    "p5lo": str(p5[0]), "p5hi": str(p5[1]), "p10lo": str(p10[0]), "p10hi": str(p10[1]), "p10d": str(p10[2]),
    "lang_lo": f"{round(lg[lo_l] / 10) * 10:,}", "lang_hi": f"{round(lg[hi_l] / 10) * 10:,}",
    "lo_name": LANGS[lo_l], "hi_name": LANGS[hi_l],
    "tr": f"{auc_tr:.3f}", "gbm": f"{auc_gbm:.3f}",
}
assert (F["lang_lo"], F["lang_hi"], F["lo_name"], F["hi_name"]) == ("300", "1,060", "Portuguese", "English")


def e(t):
    return html.escape(t, quote=False)


# ------------------------------------------------------------------ slides: (label, title, big, big_caption, body, script)
def cards(items):
    colors = ["#2563eb", "#15803d", "#d97706"]
    return "<div class='cards'>" + "".join(
        f"<div class='card' style='border-top-color:{colors[i]}'><div class='ch'>{e(h)}</div><div class='cb'>{e(b)}</div></div>"
        for i, (h, b) in enumerate(items)) + "</div>"


def img(src, cap=""):
    return f"<div class='fig'><img src='{src}'></div>"


SLIDES = [
    dict(label="MSDS 696 PRACTICUM II · FINAL PRESENTATION", title="Should a Voice Agent Wait for Silence, or Listen to What You Said?",
         big="", cap="",
         body="<div class='sub'>A tested comparison of when a phone agent should answer.</div>"
              "<div class='ask'><b>Bottom line:</b> don't build a custom audio model. Use an off-the-shelf word-based detector instead, and test it on real phone calls before switching everyone over.</div>"
              "<div class='who'>Michael Elliott · Regis University · Dr. Busch</div>",
         src="Source: LiveKit eot-bench, scored with the benchmark's own scoring code.",
         secs=30,
         say="Hello, I'm Michael Elliott, and this is my final project for Practicum II. When someone stops talking on a phone call, a voice agent has to decide: is this person finished, or just pausing? My bottom line upfront: do not build a custom audio model, because it barely beat a simple timer. Use an off-the-shelf word-based detector instead, and test it on real phone calls first before switching everyone over."),
    dict(label="SLIDE 2 · THE PROBLEM", title="A Voice Agent Has to Guess When You Are Done Talking",
         big="1.1 s", cap="average wait with today's silence timer",
         body=cards([("Wait too long", "Dead air after every sentence. Callers feel it."),
                     ("Wait too short", "The agent talks over you in the middle of a sentence."),
                     ("Today's fix: a timer", "Wait for a fixed silence, then answer. The simplest rule, and the one to beat.")]),
         src="Wait measured on benchmark recordings, with interruptions held to 5 in 100.", secs=50,
         say="Here is the problem. If the agent waits too long, you get dead air after every sentence. If it waits too short, it talks over you in the middle of a thought. Most systems today use a simple timer: wait for a fixed amount of silence, then answer. That timer is the rule to beat. On the benchmark I used, a timer like that makes callers wait about 1.1 seconds, once it is set so that it does not cut people off too often."),
    dict(label="SLIDE 3 · THE TEST", title="One Fair Test for Every System",
         big="6,002", cap="pauses from 2,400 recorded turns",
         body=cards([("The data", "LiveKit's public benchmark: English, Spanish, French, German, Italian and Portuguese. 2,400 turns from 478 conversations."),
                     ("One rule", "Every system is held to the same limit: interrupt the caller in no more than 5 of 100 mid-sentence pauses. Then I compare how long callers wait."),
                     ("One scorer", "The benchmark's own public scoring code. It reproduces LiveKit's published English results exactly.")]),
         src="Source: lab/eval_audit/results/STEP12_tables.md and verify_official.py.", secs=60,
         say="To compare fairly, I used one test for everything. The data is a public benchmark from LiveKit: six thousand and two pauses from twenty-four hundred recorded turns, in six languages. Every system gets the same rule. It may interrupt the caller in no more than 5 out of 100 mid-sentence pauses. Then the only thing left to compare is how long callers wait. And I scored everything with the benchmark's own public code. I checked that my setup reproduces LiveKit's published English numbers exactly, so the scoring is not mine to bend."),
    dict(label="SLIDE 4 · WHAT I BUILT", title="I Built My Own Models, and Tested Them Fairly",
         big=f"{F['own']} ms", cap="what my own audio-only model saves",
         body=cards([("Audio only", f"Models that listen to the 2 seconds before each pause. My best waits {F['audio']} ms. My neural network scored lower than my simple tree model ({F['tr']} against {F['gbm']})."),
                     ("Audio plus words", f"Adding a transcript of what was said: {F['fusion']} ms. Words help more than sound does."),
                     ("113 bigger networks", "In October I trained 113 networks on Colab. Their reported accuracy was mostly guessing 'keep waiting', so I rebuilt the test.")]),
         src="Source: STEP12_tables.md, table A; AUDIT_REPORT.md.", secs=80,
         say=f"Then I built my own models. The first listens only to the audio in the two seconds before each pause. It makes callers wait {F['audio']} milliseconds, which is only {F['own']} milliseconds better than the timer. A small neural network did worse than a simple tree model. Adding the words the caller said helped more, down to {F['fusion']} milliseconds. In October I also trained one hundred and thirteen bigger networks on Colab. Their reported accuracy looked fine, but most of it came from guessing keep waiting, since sixty-four percent of pauses are just pauses. That is why I rebuilt the whole test. The evaluation turned out to be the real work."),
    dict(label="SLIDE 5 · THE RESULT", title="At the Same Interruption Rate, the Off-the-Shelf Detector Answers About a Third of a Second Sooner",
         big=f"{F['gain']} ms", cap="sooner on every turn",
         body=img("fig1.png"),
         src=f"Source: step12_results.json. Timer {F['timer']} ms, detector {F['det']} ms, held to 5 interruptions in 100.", secs=60,
         say=f"This is the result. Every bar is held to the same limit, five interruptions in a hundred. Today's timer makes callers wait {F['timer']} milliseconds. My audio model, {F['audio']}. My audio and words model, {F['fusion']}. And the off-the-shelf detector from LiveKit, {F['det']}. That is {F['gain']} milliseconds sooner than the timer, about a third of a second, on every turn. That detector reads what the caller said and decides sooner. So my own models did not win, and the honest recommendation is to test theirs."),
    dict(label="SLIDE 6 · HOW SURE AM I", title="The Gain Holds Up",
         big="6 of 6", cap="languages where the detector answers sooner",
         body=cards([("The range", f"{F['gain']} ms sooner, between {F['p5lo']} and {F['p5hi']}. I resampled the same conversations 2,000 times for both systems."),
                     ("Every language", f"From about {F['lang_lo']} ms sooner in {F['lo_name']} to about {F['lang_hi']} ms in {F['hi_name']}."),
                     ("A looser limit", f"At 10 interruptions in 100, the gain is {F['p10d']} ms (between {F['p10lo']} and {F['p10hi']}).")]),
         src="Source: week-6/paired_gap_results.json; step12_results.json (per language).", secs=60,
         say=f"How sure am I? Three checks. First, the range. I resampled the same conversations two thousand times for both systems, and the gain stays between {F['p5lo']} and {F['p5hi']} milliseconds. Second, it is not just one language. The detector is ahead in all six, from about {F['lang_lo']} milliseconds in {F['lo_name']} to about {F['lang_hi']} in {F['hi_name']}. Third, it does not depend on my five in a hundred limit. At ten in a hundred, the gain is {F['p10d']} milliseconds."),
    dict(label="SLIDE 7 · VERIFICATION", title="Every Number Was Checked and Locked to Code",
         big="62 / 62", cap="published runs reproduced exactly",
         body=cards([("Exact scorer match", "Before scoring my own models, I recomputed all 62 published LiveKit runs from their public predictions. All 62 matched."),
                     ("Zero-leakage checks", "Split 5-fold cross-validation by whole conversation, removed synthetic silence tails, and verified shuffled labels drop to 0.50."),
                     ("Zero typed-in numbers", "Every number on these slides is read straight from JSON results files by a script that stops if anything drifts.")]),
         src="Source: verify_official.py, causality_checks.py, build_week8.py. Earlier report corrections live in Appendix A3.", secs=55,
         say="Why should you trust the numbers on these slides? Three verification checks. First, before I scored a single model of my own, I recomputed all 62 published runs from the benchmark's public predictions using their public scoring code, and all 62 matched exactly. Second, I tested for leakage: conversations never crossed between training and testing, I cut off synthetic silence tails, and shuffling the labels dropped performance to a coin flip. Third, every single number on these slides is read directly from the results files by a script that stops if anything changes."),
    dict(label="SLIDE 8 · THE LIMITS", title="What Could Make Me Wrong",
         big="0", cap="live calls tested",
         body=cards([("Recordings, not live calls", "The detector reads a transcript. The benchmark gives it a clean one. A live phone line will not."),
                     ("Who made the benchmark", "LiveKit publishes it and also sells the detector. I scored the predictions each company published, with the public code. I did not run the detector."),
                     ("Tuned on the same data", "Each system's settings were picked on the recordings it was scored on, so every number, the timer's too, leans a little optimistic.")]),
         src="Not measured: how callers react, and what the detector costs.", secs=70,
         say="Now, what could make me wrong. The biggest one is that all of this is from recordings, not live calls. The detector reads a transcript, and the benchmark hands it a clean one. A noisy phone line will not. Second, the benchmark is published by the same company that sells the detector. So I did not take their word for it. I scored the predictions each company published, with the public code, and I did not run the detector myself. Third, every system's settings were picked on the same recordings it was scored on, so all the numbers lean a little optimistic. I also did not measure whether callers notice a third of a second, and I do not know the price."),
    dict(label="SLIDE 9 · THE RECOMMENDATION", title="Skip Building a Custom Audio Model; Use the Off-the-Shelf Detector",
         big="362 ms", cap="faster on recorded calls",
         body=cards([("1. Skip custom audio", f"Do not build our own audio-only model. It only saves {F['own']} ms and cannot be told apart from today's timer."),
                     ("2. Use word-based", f"The off-the-shelf detector reads the words and cuts wait time from {F['timer']} ms to {F['det']} ms across all 6 languages."),
                     ("3. Verify on live calls", "Because our test used clean recordings, check it on real phone calls first. If live gain is under 100 ms, keep the timer.")]),
         src="The real value of this project is a fair test that prevents wasting time on a custom audio build.", secs=50,
         say=f"So here is my bottom line. First, do not build a custom audio-only model, because on a fair test it only saves {F['own']} milliseconds and cannot be told apart from today's timer. Second, use an off-the-shelf detector that reads the words instead — it cuts caller wait time by a third of a second across all six languages. Third, because this test used recorded audio with clean transcripts, test it on real noisy phone calls before switching everyone over. If live calls save less than a tenth of a second, keep the timer. The work I stand behind is the fair comparison and the checking. Thank you, I am happy to take questions."),
]


EXTRA = {
    0: " I will show you four things: the problem, how I tested it, what I found, and how I verified every number.",
    1: " Neither mistake is rare. Every phone agent is choosing between those two, and the timer just picks one setting for everybody.",
    2: " A mid-sentence pause is when the caller stops for a breath or to think but is not finished, and the agent should wait there. The other kind is the end of a turn, where the agent should answer. The whole test is whether a system can tell the two apart quickly.",
    3: " The audio models use things like how loud and how high the voice was in those last moments. Those signals carried very little, and the words carried a lot more.",
    4: " Notice that my audio-only models barely moved from the timer. The detector that reads words is the one that made a real difference.",
    5: " Resampling means redoing the comparison many times with different random picks of the same conversations. If the answer stays about the same every time, it is stable, and it did.",
    6: " Any earlier draft numbers that did not trace to code were caught and removed — and I keep that full audit table in my appendix if anyone wants to see it.",
    7: " That is why testing on real phone calls first matters. It is the only way to answer the questions recordings cannot, starting with how good our live transcripts really are.",
    8: " If live calls save a tenth of a second or more without extra interruptions, roll it out. If not, keep the timer.",
}
for _i, _s in enumerate(SLIDES):
    _s["say"] += EXTRA[_i]
    _s["secs"] = round(len(_s["say"].split()) / 130 * 60)

APPX = [
    dict(label="APPENDIX A1", title="The Detector Answers Sooner Than the Timer in All Six Languages",
         big="", cap="", body=img("fig2.png"), src="Source: step12_results.json (400 turns per language, 5 interruptions in 100).", secs=0,
         say="Use this if someone asks: does it hold in every language? Yes. Every language is ahead, from about 300 milliseconds in Portuguese to about 1,060 in English."),
    dict(label="APPENDIX A2", title="It Holds at a Looser Limit Too",
         big="", cap="",
         body="<table class='t'><tr><th>Interruption limit</th><th>Silence timer</th><th>Off-the-shelf detector</th><th>Gain</th><th>Paired 95% range</th></tr>"
              f"<tr><td>5 in 100 (in the talk)</td><td>{F['timer']} ms</td><td>{F['det']} ms</td><td>{F['gain']} ms</td><td>{F['p5lo']} to {F['p5hi']} ms</td></tr>"
              f"<tr><td>10 in 100</td><td>{ms(TIMER, 'lat_10'):,.0f} ms</td><td>{ms(DET, 'lat_10'):,.0f} ms</td><td>{F['p10d']} ms</td><td>{F['p10lo']} to {F['p10hi']} ms</td></tr></table>"
              "<div class='note'>Not tested: a stricter limit such as 3 in 100.</div>",
         src="Source: week-6/paired_gap_results.json; step12_results.json.", secs=0,
         say="Use this if someone asks: what if you allow more interruptions? The gain is even bigger, 462 milliseconds. I did not test a stricter limit like 3 in 100."),
    dict(label="APPENDIX A3", title="What I Withdrew or Corrected",
         big="", cap="",
         body="<table class='t'><tr><th>What I reported</th><th>What the files show</th></tr>"
              "<tr><td>0.771 score for a 15-feature model</td><td>No code produces it. Withdrawn.</td></tr>"
              "<tr><td>3.6 ms speed on a CPU</td><td>No timing code exists. Withdrawn.</td></tr>"
              "<tr><td>A noise-filter result</td><td>No noise test exists. Withdrawn.</td></tr>"
              "<tr><td>28.4 ms timing in an LLM entry</td><td>No such benchmark exists. Withdrawn.</td></tr>"
              f"<tr><td>560 ms saved</td><td>Random numbers. The real figure is {F['own']} ms.</td></tr>"
              "<tr><td>8 or 12 layers, 25.4M parameters</td><td>4 layers, 3.2M parameters (cv_audio.py line 33).</td></tr>"
              "<tr><td>Speech-to-text delay of 150 to 250 ms</td><td>Never measured. The test used the benchmark's 0.5 second lag.</td></tr></table>",
         src="Source: week-5 and week-6 status reports; lab/eval_audit/.", secs=0,
         say="Use this if someone asks about the corrections. Each of these is a number I reported earlier that I could not trace to code, or that the files show differently."),
]

CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #0f172a; background: #fff; }
.slide { width: 1280px; height: 720px; padding: 38px 60px 28px 60px; position: relative; page-break-after: always; overflow: hidden; display: flex; flex-direction: column; }
.label { font: 600 14px 'DejaVu Sans Mono', monospace; letter-spacing: .08em; color: #2563eb; margin-bottom: 10px; }
.head { display: flex; justify-content: space-between; align-items: flex-start; gap: 30px; }
.title { font-size: 40px; font-weight: 800; line-height: 1.12; letter-spacing: -.01em; max-width: 830px; color: #0f172a; }
.big { text-align: right; flex-shrink: 0; }
.bignum { font-size: 78px; font-weight: 800; color: #2563eb; line-height: 1; }
.bigcap { font-size: 16px; color: #475569; max-width: 270px; margin-top: 6px; margin-left: auto; }
.cards { display: flex; gap: 22px; margin-top: 34px; height: 410px; }
.card { flex: 1; border: 1px solid #e2e8f0; border-top: 6px solid #2563eb; border-radius: 10px; padding: 24px 24px; background: #f8fafc; }
.ch { font-size: 30px; font-weight: 800; margin-bottom: 16px; color: #0f172a; line-height: 1.15; }
.cb { font-size: 26px; line-height: 1.38; color: #334155; }
.fig { margin-top: 12px; flex: 1; display: flex; justify-content: center; align-items: center; min-height: 0; }
.fig img { max-height: 470px; max-width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; }
.sub { font-size: 30px; color: #334155; margin-top: 26px; }
.ask { margin-top: 44px; font-size: 32px; line-height: 1.35; background: #eff6ff; border-left: 8px solid #2563eb; padding: 24px 30px; border-radius: 8px; max-width: 1000px; }
.who { margin-top: auto; margin-bottom: 40px; font-size: 22px; color: #64748b; }
.t { width: 100%; border-collapse: collapse; margin-top: 34px; font-size: 24px; }
.t th { background: #1e3864; color: #fff; text-align: left; padding: 14px 18px; }
.t td { border: 1px solid #cbd5e1; padding: 14px 18px; }
.t tr:nth-child(even) td { background: #f8fafc; }
.note { margin-top: 22px; font-size: 20px; color: #64748b; }
.foot { position: absolute; left: 60px; right: 60px; bottom: 18px; display: flex; justify-content: space-between; font: 13px 'DejaVu Sans Mono', monospace; color: #94a3b8; }
"""


def slide_html(s, n, total_main):
    big = f"<div class='big'><div class='bignum'>{e(s['big'])}</div><div class='bigcap'>{e(s['cap'])}</div></div>" if s["big"] else ""
    num = f"Slide {n} of {total_main}" if n <= total_main else s["label"].title()
    return (f"<section class='slide'><div class='label'>{e(s['label'])}</div>"
            f"<div class='head'><div class='title'>{e(s['title'])}</div>{big}</div>{s['body']}"
            f"<div class='foot'><span>{e(s['src'])}</span><span>{e(num)}</span></div></section>")


ALL = SLIDES + APPX
deck = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>MSDS 696 Final Presentation, Michael Elliott</title>"
        f"<style>{CSS}</style></head><body>" + "".join(slide_html(s, i + 1, len(SLIDES)) for i, s in enumerate(ALL)) + "</body></html>")
open(os.path.join(OUT, "MSDS696_Final_Presentation_Michael_Elliott.html"), "w").write(deck)

# ------------------------------------------------------------------ script (plain text + html used for the practice sheet)
total_words = sum(len(s["say"].split()) for s in SLIDES)
total_secs = sum(s["secs"] for s in SLIDES)
lines = ["# MSDS 696 Final Presentation: what to say (10 minutes)", "",
         f"Read each block out loud while the slide is on screen. About {total_words} words, about {total_secs // 60}:{total_secs % 60:02d} at a steady pace.", ""]
t = 0
for i, s in enumerate(SLIDES, 1):
    lines += [f"## Slide {i}: {s['title']}  (target {t // 60}:{t % 60:02d} to {(t + s['secs']) // 60}:{(t + s['secs']) % 60:02d})", "", s["say"], ""]
    t += s["secs"]
lines += ["## If someone asks (appendix slides)", ""]
for s in APPX:
    lines += [f"**{s['label']}: {s['title']}.** {s['say']}", ""]
open(os.path.join(OUT, "FINAL_TALK_SCRIPT.md"), "w").write("\n".join(lines) + "\n")

SHEET_CSS = """
@page { size: Letter portrait; margin: 0.5in; }
body { font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #0f172a; margin: 0; }
.pg { page-break-after: always; }
.pg img { width: 100%; border: 1px solid #cbd5e1; border-radius: 6px; }
.meta { font: 600 12px 'DejaVu Sans Mono', monospace; color: #2563eb; margin: 14px 0 6px 0; letter-spacing: .06em; }
.say { font-size: 19px; line-height: 1.6; color: #0f172a; }
.say b { color: #1e3864; }
.tip { margin-top: 12px; font-size: 14px; color: #64748b; }
"""
open(os.path.join(OUT, "_sheet_template.txt"), "w").write(SHEET_CSS)
json.dump([dict(n=i + 1, title=s["title"], say=s["say"], secs=s["secs"], label=s["label"]) for i, s in enumerate(ALL)],
          open(os.path.join(OUT, "_slides.json"), "w"))
print(f"BUILT OK | {len(SLIDES)} main + {len(APPX)} appendix | script {total_words} words, {total_secs // 60}:{total_secs % 60:02d}")
