#!/usr/bin/env python3
# Copyright 2026 Vedant Jadhav (https://vedantjadhav-ai.vercel.app)
# SPDX-License-Identifier: Apache-2.0
"""Writes the TikauRT overview: docs/TikauRT.md, docs/TikauRT.html and docs/img/*.svg, all from the text and numbers below.

    python3 scripts/make_overview.py        (standard library only)

Every number has its source in bench/results/. The 20-minute curves are read from the csv file there.
"""
import csv
import html
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
RES = "../bench/results/"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

LIGHT = {"surface": "#ffffff", "page": "#f9f9f9", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
         "ours": "#257de0", "llama": "#f47230", "rest": "#a3a3a3", "box": "#f4f5f7", "wash": "#e8f1fc", "crit": "#dc3c3d",
         "link": "#1b64be"}
DARK = {"surface": "#191919", "page": "#0b0b0b", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
        "ours": "#338ced", "llama": "#e76624", "rest": "#7a7a7a", "box": "#242424", "wash": "#14263b", "crit": "#dc3c3d",
        "link": "#6aabf1"}
SVG_CSS = f"""
.viz text {{ font-family: {FONT}; fill: var(--ink); font-size: 13px; }}
.viz .s {{ fill: var(--ink2); font-size: 12px; }}
.viz .b {{ font-weight: 600; }}
.viz .halo {{ paint-order: stroke; stroke: var(--surface); stroke-width: 5px; stroke-linejoin: round; }}
.viz .grid {{ stroke: var(--grid); stroke-width: 1; }}
.viz .axis {{ stroke: var(--axis); stroke-width: 1; }}
.viz .ref {{ stroke: var(--ink2); stroke-width: 1.5; stroke-dasharray: 6 4; }}
.viz .box {{ fill: var(--box); stroke: var(--axis); stroke-width: 1; }}
.viz .panel {{ fill: none; stroke: var(--axis); stroke-width: 1; }}
.viz .rel {{ fill: var(--wash); stroke: var(--ours); stroke-width: 1; }}
.viz .arrow {{ stroke: var(--ink2); stroke-width: 1.5; fill: none; }}
.viz .head {{ fill: var(--ink2); }}
"""


def esc(s):
    return html.escape(str(s), quote=True)


class Svg:
    n = 0

    def __init__(self, name, w, h, label):
        Svg.n += 1
        self.id, self.name, self.w, self.h, self.label, self.o, self.data = f"a{Svg.n}", name, w, h, label, [], None

    def text(self, x, y, s, cls="", anchor="start"):
        self.o.append(f'<text x="{x:g}" y="{y:g}" class="{cls}" text-anchor="{anchor}">{esc(s)}</text>')

    def rect(self, x, y, w, h, cls="", fill=None, r=6):
        f = f' fill="var(--{fill})"' if fill else ""
        self.o.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" class="{cls}"{f}/>')

    def line(self, x1, y1, x2, y2, cls="grid"):
        self.o.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" class="{cls}"/>')

    def arrow(self, d, both=False):
        start = f' marker-start="url(#{self.id})"' if both else ""
        self.o.append(f'<path d="{d}" class="arrow" marker-end="url(#{self.id})"{start}/>')

    def box(self, x, y, w, h, title, lines=(), cls="box"):
        self.rect(x, y, w, h, cls)
        n = len(lines)
        top = y + h / 2 - (n * 16) / 2 + 4.5
        self.text(x + w / 2, top, title, "b", "middle")
        for i, s in enumerate(lines):
            self.text(x + w / 2, top + 17 + 16 * i, s, "s", "middle")

    def bar(self, x, y, w, h, fill, tip):
        """Horizontal bar: square at the baseline, 4px rounded at the end."""
        r = min(4, w / 2)
        d = f"M{x:g} {y:g}h{w - r:g}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{h - 2 * r:g}a{r:g} {r:g} 0 0 1 -{r:g} {r:g}h-{w - r:g}z"
        self.o.append(f'<g class="mark" tabindex="0" role="img" aria-label="{esc(tip[1])}: {esc(tip[0])}" data-v="{esc(tip[0])}" '
                      f'data-l="{esc(tip[1])}"><rect x="{x:g}" y="{y - 4:g}" width="{max(w, 24):g}" height="{h + 8:g}" fill="transparent"/>'
                      f'<path d="{d}" fill="var(--{fill})"/></g>')

    def legend(self, x, y, items, line=False):
        for name, color, width in items:
            if line:
                self.o.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 16}" y2="{y - 4}" stroke="var(--{color})" stroke-width="2"/>')
            else:
                self.rect(x, y - 10, 12, 12, fill=color, r=3)
            self.text(x + 22, y, name, "s")
            x += width

    def body(self):
        head = (f'<defs><marker id="{self.id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" '
                f'orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0 0L8 4L0 8z" class="head"/></marker></defs>')
        return head + "".join(self.o)

    def inline(self):
        d = f" data-series='{esc(json.dumps(self.data))}'" if self.data else ""
        role = "group" if any('class="mark"' in x for x in self.o) else "img"
        return (f'<svg class="viz" viewBox="0 0 {self.w} {self.h}" role="{role}" aria-label="{esc(self.label)}"{d} '
                f'style="min-width:{min(self.w, 640)}px">{self.body()}</svg>')

    def standalone(self):
        v = ";".join(f"--{k}:{c}" for k, c in LIGHT.items())
        return (f'<svg xmlns="http://www.w3.org/2000/svg" class="viz" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
                f'role="img" aria-label="{esc(self.label)}"><style>.viz{{{v}}}{SVG_CSS}</style>'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>{self.body()}</svg>\n')


# ---------------------------------------------------------------------------------------------------------------- diagrams

def architecture():
    s = Svg("architecture", 880, 668, "TikauRT architecture: app, C++ engine with a reliability layer, model file, phone and saved chat")
    s.box(26, 12, 828, 50, "The app", ["a test app today; a ready-made Android library is planned (Phase 4)"])
    s.arrow("M440 62V84")
    s.box(26, 86, 828, 38, "Bridge between Java and C++ (JNI)")
    s.arrow("M440 124V146")
    s.rect(12, 148, 856, 402, "panel", r=10)
    s.text(28, 172, "TikauRT engine: our own C++17 code, no outside libraries", "b")
    # left: the way of the text
    s.text(28, 200, "TEXT IN AND OUT", "s")
    s.box(28, 208, 176, 74, "Tokenizer", ["text to tokens", "and back"])
    s.box(214, 208, 176, 74, "Answer writer", ["one token after another,", "saves as it goes"])
    s.box(400, 208, 176, 74, "Prompt lookup", ["guesses repeated", "phrases"])
    s.arrow("M302 282V312")
    s.text(28, 304, "THE MODEL", "s")
    s.box(28, 314, 269, 82, "Model layers", ["Llama 3.2, Qwen 2.5, Gemma 3", "attention and feed-forward"])
    s.box(307, 314, 269, 82, "Chat memory (KV cache)", ["16-bit, grows only as needed,", "drops the oldest text when full"])
    s.arrow("M302 396V432")
    s.text(28, 424, "THE ARITHMETIC", "s")
    s.box(28, 434, 176, 90, "Fast kernels", ["8-bit maths on the", "phone's NEON units"])
    s.box(214, 434, 176, 90, "Exact kernels", ["slow reference to", "check the fast ones"])
    s.box(400, 434, 176, 90, "Thread pool", ["shares the work out", "between the cores"])
    # right: reliability
    s.rect(596, 188, 256, 350, "rel", r=10)
    s.text(612, 210, "RELIABILITY LAYER", "s b")
    s.box(610, 220, 228, 70, "CPU governor", ["moves the work to the fastest", "cores Android allows"])
    s.box(610, 300, 228, 70, "Clock monitor", ["sees heat slow-downs that", "Android does not report"])
    s.box(610, 380, 228, 70, "Memory governor", ["watches free memory and", "gives memory back"])
    s.box(610, 460, 228, 70, "Session file", ["saves the chat, brings it back", "after the app was killed"])
    # below
    s.box(28, 588, 269, 66, "Packed model file", ["on flash, read in place,", "Android may drop it any time"])
    s.arrow("M116 588V526")
    s.box(307, 588, 269, 66, "The phone", ["Moto G54: 2 fast cores, 6 small ones"])
    s.arrow("M488 526V586")
    s.box(596, 588, 256, 66, "Saved chat", ["in the app's private storage"])
    s.arrow("M724 532V586", both=True)
    return s


def token_path():
    s = Svg("token_path", 880, 262, "How one token is made: tokens go through the model layers, the most likely next token is added and the loop repeats")
    s.box(10, 84, 104, 62, "Tokens", ["the text so far"])
    s.arrow("M114 115H138")
    s.box(140, 84, 104, 62, "Embedding", ["token to numbers"])
    s.arrow("M244 115H282")
    s.rect(266, 38, 390, 136, "panel", r=10)
    s.text(282, 60, "Repeated for every layer (16 in Llama 3.2 1B, 26 in Gemma 3 1B)", "s")
    s.box(284, 78, 166, 78, "Attention", ["looks back at the text", "through the chat memory"])
    s.arrow("M450 117H474")
    s.box(476, 78, 166, 78, "Feed-forward", ["most of the arithmetic", "happens here"])
    s.arrow("M642 117H676")
    s.box(678, 84, 90, 62, "Output", ["score per word"])
    s.arrow("M768 115H790")
    s.box(792, 84, 78, 62, "Next", ["best score"], "rel")
    s.arrow("M831 146V216H62V148")
    s.text(446, 208, "the new token joins the text, and the loop runs again", "s", "middle")
    s.text(446, 244, "Each round has to read all the model's weights from memory. That, not the arithmetic, limits writing speed.", "s", "middle")
    return s


def model_file():
    s = Svg("model_file", 880, 330, "Why private memory is low: llama.cpp's default makes a private copy of the weights, TikauRT uses the packed file directly")
    s.text(12, 24, "llama.cpp, default settings", "b")
    s.box(12, 38, 180, 74, "Model file", ["on flash"])
    s.arrow("M192 75H222")
    s.box(224, 38, 190, 74, "File pages in memory", ["899 MB", "Android may drop them"])
    s.arrow("M414 75H444")
    s.box(446, 38, 214, 74, "Rearranged private copy", ["about 900 of the 1,031 MB private", "Android cannot drop it"])
    s.arrow("M660 75H690")
    s.box(692, 38, 176, 74, "Fast kernels", ["read the copy"])
    s.line(12, 142, 868, 142)
    s.text(12, 172, "TikauRT", "b")
    s.box(12, 186, 180, 74, "Packed model file", ["rearranged once,", "beforehand, by tikau_pack"], "rel")
    s.arrow("M192 223H222")
    s.box(224, 186, 190, 74, "File pages in memory", ["896 MB", "Android may drop them"], "rel")
    s.arrow("M414 223H690")
    s.text(552, 214, "no copy", "s", "middle")
    s.box(692, 186, 176, 74, "Fast kernels", ["read the file pages"], "rel")
    s.text(12, 294, "Measured with Qwen 2.5 1.5B (Q4_0, a 937 MB file). Private memory: 1,031 MB with llama.cpp, 95 MB with TikauRT.", "s")
    s.text(12, 312, "Packing only changes the order of the bytes: same size, same values.", "s")
    return s


def survive():
    s = Svg("survive", 880, 250, "How an answer survives a kill: the chat is saved while it grows and read back when the app is opened again")
    s.box(10, 20, 150, 78, "Reads the question", ["saves every", "128 tokens"])
    s.arrow("M160 59H182")
    s.box(184, 20, 150, 78, "Writes the answer", ["saves every", "32 tokens"])
    s.arrow("M334 59H356")
    s.rect(358, 20, 150, 78, "box")
    s.o.append('<path d="M425 32l16 16m0 -16l-16 16" stroke="var(--crit)" stroke-width="3" stroke-linecap="round"/>')
    s.text(433, 68, "Android kills the app", "b", "middle")
    s.text(433, 86, "memory is gone", "s", "middle")
    s.arrow("M508 59H530")
    s.box(532, 20, 150, 78, "App opened again", ["finds the", "unfinished answer"])
    s.arrow("M682 59H704")
    s.box(706, 20, 164, 78, "Goes on writing", ["same text as if", "nothing had happened"], "rel")
    s.box(10, 178, 860, 50, "Saved chat on flash", ["every save has a checksum, so a half-written one is noticed and the one before it is used"], "rel")
    s.arrow("M85 98V176")
    s.arrow("M259 98V176")
    s.arrow("M607 178V100")
    s.text(95, 142, "save", "s")
    s.text(269, 142, "save", "s")
    s.text(617, 142, "read back: 41 to 44 ms for a 1,176-token chat", "s")
    return s


# ------------------------------------------------------------------------------------------------------------------ charts

def hbars(name, label, rows, vmax, unit, legend=None, w=760, left=250):
    """rows: (label, sub, value, color) or None for a gap."""
    top = 34 if legend else 8
    h = top + sum(34 if r else 12 for r in rows) + 6
    s = Svg(name, w, h, label)
    if legend:
        s.legend(left, 14, legend)
    y, right = top, 90
    y0 = y
    for r in rows:
        if not r:
            y += 12
            continue
        text, sub, v, color = r
        if text:
            s.text(left - 12, y + (13 if sub else 18), text, "b" if color == "ours" and not legend else "", "end")
        if sub:
            s.text(left - 12, y + 28, sub, "s", "end")
        bw = max(2, v / vmax * (w - left - right))
        shown = f"{v:,g}{unit}"
        who = next((n for n, c, _ in legend if c == color), "") if legend else ""
        s.bar(left, y + 4, bw, 20, color, (shown, " ".join(x for x in (text or prev, sub, who) if x)))
        s.text(left + bw + 8, y + 18.5, shown, "b" if color == "ours" else "")
        prev = text or prev if r else ""
        y += 34
    s.line(left, y0, left, y, "axis")
    return s


def memory_chart():
    return hbars("memory", "Peak private memory by engine, Qwen 2.5 1.5B", [
        ("TikauRT", "4-bit", 95, "ours"),
        ("MNN, file mapped", "4-bit", 101, "rest"),
        ("llama.cpp, no rearranging", "4-bit; halves its prompt speed", 126, "rest"),
        ("LiteRT-LM", "8-bit, a larger model file", 435, "rest"),
        ("MNN, default", "4-bit", 1006, "rest"),
        ("llama.cpp, default", "4-bit", 1031, "rest")], 1031, " MB")


RATIOS = [  # model, prompt low/high (25 December), writing low/high (15 December); percent of llama.cpp, back-to-back runs
    ("Qwen 2.5 0.5B", "Q4_K_M", (235, 268), (106, 114)),
    ("Gemma 3 1B", "Q4_K_M", (240, 247), (104, 108)),
    ("Qwen 2.5 1.5B", "Q4_0", (106, 110), (98, 104)),
    ("Qwen 2.5 1.5B", "Q4_K_M", (104, 113), (84, 124)),
    ("Llama 3.2 1B", "Q4_K_M", (102, 102), (96, 101)),
]


def rng(a):
    return f"{a[0]}%" if a[0] == a[1] else f"{a[0]}–{a[1]}%"


def ratio_chart():
    w, h, left, pw, gap = 760, 306, 134, 262, 56
    s = Svg("ratio", w, h, "Speed compared with llama.cpp, by model: reading the prompt and writing")
    for p, title in enumerate(("Reading the prompt", "Writing")):
        x0 = left + p * (pw + gap)
        X = lambda v: x0 + (v - 50) / 250 * pw
        s.text(x0, 18, title, "b")
        for t in (50, 100, 200, 300):
            if t != 100:
                s.line(X(t), 52, X(t), 262)
            s.text(X(t), 280, f"{t}%", "s", "middle")
        s.line(X(100), 52, X(100), 262, "ref")
        s.text(X(100), 43, "llama.cpp = 100%", "s", "middle")
        for i, r in enumerate(RATIOS):
            y, (lo, hi) = 74 + i * 42, r[2 + p]
            if p == 0:
                s.text(left - 14, y, r[0], "", "end")
                s.text(left - 14, y + 16, r[1], "s", "end")
            tip = f'data-v="{rng((lo, hi))}" data-l="{esc(r[0])} {r[1]}, {title.lower()}"'
            dots = "".join(f'<circle cx="{X(v):.1f}" cy="{y + 2}" r="5" fill="var(--ours)" stroke="var(--surface)" stroke-width="2"/>'
                           for v in sorted({lo, hi}))
            s.o.append(f'<g class="mark" tabindex="0" role="img" aria-label="{esc(r[0])} {r[1]}, {title.lower()}: {rng((lo, hi))}" {tip}>'
                       f'<rect x="{X(lo) - 14:.1f}" y="{y - 12}" width="{X(hi) - X(lo) + 28:.1f}" height="28" fill="transparent"/>'
                       f'<line x1="{X(lo):.1f}" y1="{y + 2}" x2="{X(hi):.1f}" y2="{y + 2}" stroke="var(--ours)" stroke-width="4"/>{dots}</g>')
            if hi < 100:  # to the left, clear of the 100% line
                s.text(X(lo) - 12, y + 6.5, rng((lo, hi)), "halo", "end")
            else:
                s.text(X(hi) + 12, y + 6.5, rng((lo, hi)), "b halo" if lo > 100 else "halo")
    s.text(left, 300, "Lowest to highest of the back-to-back runs. More than 100% means TikauRT is faster.", "s")
    return s


def sustained_chart():
    rows = {"3": [], "4": []}
    with open(os.path.join(ROOT, "bench/results/2026-12-24_compare_sustained.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["run"] in rows:
                rows[r["run"]].append((int(r["t_sec"]) / 60, float(r["tg_tps"]), float(r["pp_tps"])))
    w, h, left, right = 760, 420, 44, 16
    s = Svg("sustained", w, h, "Speed over 20 minutes of constant load: TikauRT and llama.cpp")
    s.legend(left, 16, [("TikauRT (run 4)", "ours", 150), ("llama.cpp (run 3)", "llama", 150)], line=True)
    X = lambda t: left + t / 20 * (w - left - right)
    panels = []
    for k, (title, col, vmax, ticks, y0, ph) in enumerate((("Writing, tokens per second", 1, 15, (0, 5, 10, 15), 58, 130),
                                                           ("Reading the prompt, tokens per second", 2, 60, (0, 20, 40, 60), 246, 130))):
        Y = lambda v: y0 + ph - v / vmax * ph
        s.text(left, y0 - 12, title, "b")
        for t in ticks:
            s.line(left, Y(t), w - right, Y(t), "axis" if t == 0 else "grid")
            s.text(left - 8, Y(t) + 4, t, "s", "end")
        for run, color in (("3", "llama"), ("4", "ours")):
            pts = " ".join(f"{X(r[0]):.1f},{Y(r[col]):.1f}" for r in rows[run])
            s.o.append(f'<polyline points="{pts}" fill="none" stroke="var(--{color})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        panels.append([y0, y0 + ph])
    for t in (0, 5, 10, 15, 20):
        s.text(X(t), 396, t, "s", "middle")
    s.text(X(10), 414, "minutes", "s", "middle")
    s.data = {"left": left, "right": w - right, "max": 20, "panels": panels,
              "series": [{"name": "TikauRT", "c": "ours", "p": [[round(a, 2), b, c] for a, b, c in rows["4"]]},
                         {"name": "llama.cpp", "c": "llama", "p": [[round(a, 2), round(b, 1), round(c, 1)] for a, b, c in rows["3"]]}]}
    return s


def background_chart():
    return hbars("background", "Speed with the app in the background, with and without the CPU governor", [
        ("Writing", None, 7.35, "rest"), (None, None, 15.5, "ours"), None,
        ("Reading the prompt", None, 26.7, "rest"), (None, None, 51.0, "ours")], 51, " tok/s",
        legend=[("without the CPU governor", "rest", 210), ("with it", "ours", 100)], left=170)


def quality_chart():
    return hbars("quality", "Accuracy lost to speed shortcuts, by engine", [
        ("Q4_0 model", None, 0.16, "ours"), (None, None, 1.31, "llama"), None,
        ("Q4_K_M model", None, 0.76, "ours"), (None, None, 1.68, "llama")], 1.68, "%",
        legend=[("TikauRT", "ours", 110), ("llama.cpp", "llama", 110)], left=170)


# ---------------------------------------------------------------------------------------------------------------- the text

def L(text, file):
    return f"[{text}]({RES}{file})"


TECH = ["What we do", "Measured", "Whose idea", "Details"]


def all_results():
    """Every page in bench/results with its title, newest first."""
    d = os.path.join(ROOT, "bench/results")
    out = []
    for f in sorted((f for f in os.listdir(d) if f.endswith(".md")), reverse=True):
        with open(os.path.join(d, f), encoding="utf-8") as page:
            title = next(line for line in page if line.startswith("# "))[2:].strip()
        title = re.sub(r"\s*\((\d{4}-\d\d-\d\d)\)$", "", title).replace("`", "").replace("*", "")
        out.append(f"{f[:10]}: {L(title, f)}")
    return out


DOC = [
    ("title", "TikauRT", "The phone inference engine that does not lose your chat"),
    ("p", "Made from scratch by **[Vedant Jadhav](https://vedantjadhav-ai.vercel.app)**."),
    ("p", "TikauRT runs AI language models on an ordinary Android phone, without internet. We wrote the engine ourselves in C++, without "
          "outside libraries. Its name comes from the Hindi word *tikau*, durable, and that is the aim: a chat that keeps going when the phone "
          "is hot, busy or short of memory."),
    ("p", "On our test phone, a mid-range Moto G54, it **writes as fast as llama.cpp**, the best-known engine of this kind, while using **11 to 28 "
          "times less private memory**. In 100 stress runs over two nights the app was killed 120 times, and **no answer was lost**."),
    ("tiles", [("32 MB", "private memory, against 913 MB with llama.cpp", "Llama 3.2 1B, 20-minute test"),
               ("100 of 100", "answers finished with the right text", "after 120 kills of the app"),
               ("0.04 s", "to bring back a long chat, instead of 29.5 s", "1,176 tokens, Llama 3.2 1B"),
               ("2.4×", "llama.cpp's speed at reading prompts", "Gemma 3 1B and Qwen 2.5 0.5B only")]),
    ("note", "*Private memory* is memory Android cannot take back without closing the app. The model file itself (about 800 MB) also sits in "
             "memory with both engines, but Android can drop it and read it again."),

    ("h2", "claims", "What we can claim"),
    ("p", "Each claim holds for the conditions beside it. Quote both together. All of it was measured on one phone."),
    ("table", "Claims and their evidence", ["Claim", "What we measured", "Conditions"], [
        ["**Writes as fast as llama.cpp, with 11 to 28 times less private memory**",
         "Typical round 11.6 tok/s for both; 32 against 913 MB. With Qwen 2.5 1.5B: 95 against 1,031 MB",
         "llama.cpp with default settings, 2 threads. " + L("20-minute test", "2026-12-24_compare_sustained.md") + ", "
         + L("memory", "2026-12-15_phase2_qwen1.5b_q4_0.md")],
        ["**Never lost an answer in our stress test**",
         "100 runs, 120 kills (60 by Android for lack of memory, 60 forced by us). Every answer finished with exactly the same text",
         "Llama 3.2 1B and Gemma 3 1B, 450-token answers. " + L("First night", "2026-12-24_app_stress.md") + ", " + L("second night", "2026-12-25_app_stress.md")],
        ["**Brings a long chat back in under 50 ms**",
         "41 to 44 ms from the saved file; reading the text again took 29.5 s",
         "The file was probably still in the phone's memory; from flash it may take longer. " + L("Saved chats", "2026-12-23_session_file.md")],
        ["**Reads prompts at least as fast as llama.cpp, and about 2.4 times as fast on some models**",
         "Gemma 3 1B: 2.40 to 2.47 times. Qwen 2.5 0.5B: 2.35 to 2.68 times. Llama 3.2 1B and Qwen 2.5 1.5B: 1.02 to 1.13 times",
         "512-token prompts, both on the 2 fast cores. The large lead only with model files using a format (Q5_0) that the llama.cpp version we tested does not "
         "speed up. " + L("Prompt speed", "2026-12-25_prompt_speed.md")],
        ["**Reads prompts as fast as MNN, when each engine may use the small cores too**",
         "52.6 against 49.7 tok/s for MNN's best setting and 44.5 for llama.cpp's",
         "Qwen 2.5 1.5B in 4 bits, 512-token prompt, 4 rounds; one model, one phone. On the 2 fast cores alone MNN is 1.4 times as fast. "
         + L("Prompts on more cores", "2026-12-25_prompt_cores.md")],
        ["**Twice as fast in the background as without our core control**",
         "Writing 7.35 to 15.5 tok/s, prompts 26.7 to 51.0",
         "TikauRT with and without its CPU governor, Qwen 2.5 0.5B. Other engines not tested. " + L("CPU governor", "2026-12-16_cpu_governor.md")],
        ["**Loses less accuracy to speed shortcuts than llama.cpp**",
         "0.16% against 1.31%, and 0.76% against 1.68% (perplexity above the exact calculation)",
         "Qwen 2.5 1.5B in two formats, 5,100 tokens of one test text. " + L("Quality", "2026-12-15_quality_perplexity.md")],
        ["**Writing speed holds for 20 minutes on battery**",
         "12.79 tok/s at the start, 12.78 at the end. Prompt speed fell 7% when the phone lowered its clock",
         "Llama 3.2 1B, app on screen, one run. " + L("Battery test", "2026-12-23_app_battery_llama1b.md")],
        ["**Follow-up questions are read in about half a second**",
         "The fourth question of a chat was read in 0.4 s, against 2.7 s for reading the whole chat again (Llama 3.2 1B)",
         "A short chat of four questions, engine from the command line. Other engines can keep a chat too; not compared. " + L("Chat memory", "2026-12-24_chat_memory.md")],
        ["**Answers as JSON always have the asked form**",
         "All 64 answers in two forms could be read. Writing: 11.8 tok/s, against 12.2 without a form (Llama 3.2 1B, not the same texts)",
         "Three models; answers that reach their length limit are cut off. The form is certain, the content is not. " + L("JSON", "2026-12-24_json_download_documents.md")],
    ]),

    ("h2", "ahead", "Where others are ahead"),
    ("list", [
        "**MNN, Alibaba's engine, does more per core.** On the two fast cores it reads prompts 1.4 times as fast as TikauRT (57.2 against 40.5 tok/s, "
        "Qwen 2.5 1.5B); TikauRT is level only because it uses four small cores as well. MNN also writes faster: 15 to 20% in one session, 7% in "
        "another, level in a third. With its model file mapped it needs about as little private memory (94 against 86 MB). The two use different 4-bit formats. "
        + L("Side by side", "2026-12-25_prompt_speed.md") + ", " + L("more cores", "2026-12-25_prompt_cores.md") + ".",
        "**llama.cpp writes 5% faster when it gets six cores.** On the two fast cores alone the two are level. " + L("More cores", "2026-12-25_prompt_cores.md") + ".",
        "**Others do far more.** They run many more models, and on graphics chips. TikauRT runs three model families, on the CPU only.",
        "**Saving a chat is not unique.** llama.cpp also has functions to save its state. We have not tested how other engines or their apps "
        "recover from a kill, so we do not say that they lose chats.",
    ]),

    ("h2", "graphs", "The measurements"),
    ("h3", "Private memory"),
    ("fig", memory_chart, "Peak private memory with Qwen 2.5 1.5B. TikauRT and MNN (with the file mapped) are level; llama.cpp's default needs 11 times as much.",
     ["Engine", "Format", "Peak private memory"],
     [["TikauRT", "4-bit", "95 MB"], ["MNN, file mapped", "4-bit", "101 MB"], ["llama.cpp, no rearranging", "4-bit", "126 MB"],
      ["LiteRT-LM", "8-bit", "435 MB"], ["MNN, default", "4-bit", "893–1,006 MB"], ["llama.cpp, default", "4-bit", "1,031 MB"]]),
    ("h3", "Speed against llama.cpp"),
    ("fig", ratio_chart, "Speed as a share of llama.cpp's, 512-token prompts (25 December) and 128 written tokens (15 December). TikauRT is clearly ahead on two models "
     "at reading prompts, slightly on the others, and about level at writing. Both engines on the two fast cores only.",
     ["Model", "Format", "Reading the prompt", "Writing"], [[r[0], r[1], rng(r[2]), rng(r[3])] for r in RATIOS]),
    ("h3", "Twenty minutes of constant load"),
    ("fig", sustained_chart, "Llama 3.2 1B, 128-token prompts and 128 written tokens, back to back. The curves are the best-matched pair of the four runs: "
     "neither had a cooling break. Neither engine fades, and the phone kept its fast cores at 1.63 GHz of 2.2 for both.",
     ["Run", "Engine", "Writing, median", "Prompt, median", "Private memory"],
     [["1", "TikauRT", "11.62 tok/s", "43.9 tok/s", "32 MB"], ["2", "llama.cpp", "11.57 tok/s", "45.6 tok/s", "913 MB"],
      ["3", "llama.cpp", "11.61 tok/s", "45.5 tok/s", "913 MB"], ["4", "TikauRT", "11.63 tok/s", "44.1 tok/s", "32 MB"]]),
    ("h3", "In the background"),
    ("fig", background_chart, "When the user leaves the app, Android takes one of the two fast cores away without telling the app. TikauRT notices and moves "
     "its work. Qwen 2.5 0.5B, app with a foreground service (a running notification). Without one Android takes both fast cores, and freezes the app soon after another "
     "one is opened; the answer then goes on when the app is opened again. " + L("Test", "2026-12-25_background_answer.md") + ".",
     ["", "Without the CPU governor", "With it"], [["Writing", "7.35 tok/s", "15.5 tok/s"], ["Reading the prompt", "26.7 tok/s", "51.0 tok/s"]]),
    ("h3", "Accuracy"),
    ("fig", quality_chart, "How much worse the model predicts a test text than with exact arithmetic (perplexity; lower is better). Qwen 2.5 1.5B.",
     ["Model format", "TikauRT", "llama.cpp"], [["Q4_0", "+0.16%", "+1.31%"], ["Q4_K_M", "+0.76%", "+1.68%"]]),
    ("h3", "Reliability"),
    ("table", "Reliability tests in the app", ["Test", "Runs", "Result"], [
        ["App in the background, memory filled until Android kills it", "40", "40 answers finished, same text"],
        ["App on screen, memory filled by a tool that Android cannot close", "20", "App killed each time; 20 answers finished, same text"],
        ["App killed directly at a random moment, every other run twice", "40", "40 answers finished, same text"],
        ["App on screen, memory filled by an ordinary background app", "7", "App stayed alive in all 7; Android closed the other app"],
        ["Three 10-minute chats with the faster prompt code", "85 answers", "All as expected, no crash, no slow-down"],
        ["Battery saver switched on and off during answers, on screen and in the background", "14 answers", "14 answers finished, same text; the speed was the same with and without it"],
        ["Three 30-minute chats, one per model", "244 answers", "All as expected, no crash, no slow-down"],
    ]),
    ("p", "Details: " + L("stress runs and chats", "2026-12-24_app_stress.md") + ", " + L("the second night", "2026-12-25_app_stress.md") + ", " + L("app on screen", "2026-12-24_front_kill.md") + ", "
          + L("battery saver", "2026-12-25_battery_saver.md") + "."),

    ("h2", "architecture", "Architecture"),
    ("fig", architecture, "The parts of TikauRT. The left side makes the text; the reliability layer on the right keeps it going.", None, None),
    ("table", "Main parts and where they are in the code", ["Part", "What it does", "Code"], [
        ["Tokenizer", "Splits text into the model's tokens. Matches Hugging Face on 20 of 20 tricky test strings", "`tokenizer.cpp`"],
        ["Answer writer", "Produces the answer, saves as it goes, continues after a kill", "`resumable.cpp`"],
        ["Prompt lookup", "Guesses phrases that already occurred and checks several tokens at once. Same text, 30 to 62% faster in three tasks that "
         "repeat their input", "`lookup.cpp`"],
        ["Word choice", "The most likely word, or a random one among the likely, which a kill does not change. Can be held to a JSON form", "`sampler.cpp`, `json_schema.cpp`"],
        ["Chat", "Puts a question behind the chat so far, so that only the new part is read; leaves out the oldest turns when it gets too long", "`chat.cpp`"],
        ["Model layers, chat memory", "The transformer itself and its KV cache, with a limit that can shrink while it runs", "`model.cpp`"],
        ["Fast and exact kernels", "The arithmetic. The fast ones give the same bits on phone and PC", "`kernels_neon.cpp`, `kernels_fast.cpp`, `kernels_ref.cpp`"],
        ["Thread pool", "Shares the work between cores. The number of threads never changes the text", "`threadpool.cpp`"],
        ["CPU governor", "Notices when Android takes a core away or another app keeps it busy, and re-plans", "`cpu_governor.cpp`"],
        ["Clock monitor", "Reads the cores' real speed, because Android reported no heat while the phone slowed down", "`clock_monitor.cpp`"],
        ["Memory governor", "Frees memory in steps when the phone runs short", "`memory_governor.cpp`"],
        ["Session file", "The saved chat, with checksums against half-written saves", "`session_file.cpp`"],
        ["Android library", "What an app uses: chats, model download that goes on after interruptions, questions about a document. 0.5 MB", "`android/tikau`"],
    ]),
    ("h3", "How one token is made"),
    ("fig", token_path, "The loop behind every answer.", None, None),
    ("h3", "Why it needs so little private memory"),
    ("fig", model_file, "llama.cpp rearranges the weights into a private copy when it loads a model. TikauRT does that once, beforehand, and stores the result.", None, None),
    ("h3", "How an answer survives a kill"),
    ("fig", survive, "The chat is on flash before Android kills the app, so there is something to go on with.", None, None),

    ("h2", "techniques", "The techniques"),
    ("p", "The engine's code is our own, except for a few small pieces named in [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md). The ideas are not all new. *Ours* means "
          "that we worked it out for this engine; we have not searched papers or patents for the same idea, so we do not call it an invention. *Known* means that others "
          "published or used the idea before, and we built our own version. All numbers are from the Moto G54."),
    ("h3", "Keeping the chat"),
    ("table", "Techniques that keep the chat", TECH, [
        ["**Session log.** The chat's cache is saved in small pieces that are only ever added, each with a checksum tied to the piece before it. The text's tokens are in "
         "the same piece, so the two can never disagree", "A 1,176-token chat is back in 41 to 44 ms, instead of 29.5 s", "Ours; saving a cache is known", L("Log", "2026-12-23_session_file.md")],
        ["**Same words after a kill.** The random number for a word depends only on a seed and the word's position, so nothing about it has to be saved",
         "Same answers after 6 to 8 kills in a chat with random wording", "Ours", L("Test", "2026-12-24_chat_memory.md")],
        ["**Reading only what is new.** The next question goes on from the tokens the model really wrote; the oldest turns are cut out as whole turns",
         "Fourth question read in 0.44 s, instead of 2.66 s", "Known idea", L("Test", "2026-12-24_chat_memory.md")],
        ["**Sliding cache.** When it is full, the first tokens and the newest half stay and move together, in place", "18 ms, against about 12 s for reading again. Costs 1 to 2% in accuracy, and no more after 20 times",
         "Known idea", L("Test", "2026-12-23_kv_window.md") + ", " + L("long chats", "2026-12-25_long_chats.md")],
    ]),
    ("h3", "Using little memory"),
    ("table", "Techniques that save memory", TECH, [
        ["**Packed model file.** The weights are put in the order the fast code needs once, in the file, not at every start in private memory. No bit of them is lost",
         "95 MB private memory, against 1,031 MB with llama.cpp", "Known idea (MNN's mapped file does the same); our layout", L("Test", "2026-12-15_phase2_qwen1.5b_q4_0.md")],
        ["**Parking.** In the background the chat is saved and nearly all memory is given back", "859 to 15 MB in 90 ms; first word again after 109 ms", "Ours", L("Test", "2026-12-23_memory_rule.md")],
        ["**Memory governor.** Three levels, cheapest step first: save more often, free buffers, and only then shorten the chat memory",
         "Works in tests with pretended shortage; never needed so far on the 12 GB phone", "Ours", L("Rule", "2026-12-23_memory_rule.md")],
        ["**Half-size cache.** Numbers in the cache take 16 bits instead of 32", "Half the memory, no measurable loss of accuracy", "Known idea", L("Test", "2026-12-16_kv_fp16.md")],
        ["**Forgetting what Gemma cannot see.** Most of its layers look only at the last 512 tokens, so older pages are given back", "27 MB less at 1,800 tokens", "Ours", L("Test", "2026-12-23_gemma_old_pages.md")],
    ]),
    ("h3", "Being fast"),
    ("table", "Techniques for speed", TECH, [
        ["**CPU governor.** One cheap check before each step notices that Android took a core away, and moves the work to the best cores left", "Writing in the background 7.35 to 15.5 tok/s",
         "Ours", L("Test", "2026-12-16_cpu_governor.md")],
        ["**Dealing out work in pieces.** A core that another app keeps busy takes fewer; one that holds the others back is dropped", "Prompts 35% faster with a busy core", "Known idea for the pieces; dropping a core is ours",
         L("Test", "2026-12-16_cpu_governor.md")],
        ["**Small cores help with prompts.** The work is dealt out by speed, so nobody waits for a small core at the end. Writing stays on the fast cores, and small cores are added only while two others stay free",
         "Prompts 26 to 46% faster, with the same bits as result; 16% less battery for the same text with the screen on (Llama, one run)", "Known idea to share by speed; when to use which cores is ours", L("Test", "2026-12-25_prompt_cores.md") + ", " + L("battery", "2026-12-25_prompt_energy.md")],
        ["**Interleaved kernels.** The numbers of 8 tokens lie side by side, so one instruction stream serves all 8", "Prompts 4.5 to 15% faster per step, with the same bits as result", "Known idea, our code",
         L("Test", "2026-12-25_prompt_speed.md")],
        ["**Attention in blocks.** Four tokens and all heads that share a piece of the cache use it while it is close to the core", "Prompts from 22.2 to 25.8 tok/s", "Known idea, our code",
         L("Test", "2026-12-15_phase2_qwen1.5b_q4_0.md")],
        ["**Prompt lookup.** Guesses that a phrase repeats and checks several tokens at once. The text stays the same", "30 to 62% faster writing in three tasks that repeat their input; nothing elsewhere", "Known idea",
         L("Test", "2026-12-23_lookup.md")],
        ["**Reading the real clock.** Android reported no heat while the phone slowed down, so the engine reads the cores' own counters", "Shows the drop that Android's signal missed", "Ours", L("Test", "2026-12-16_thermal_signals.md")],
    ]),
    ("h3", "Useful answers"),
    ("table", "Techniques for answers", TECH, [
        ["**Answers in a JSON form.** Only words that still fit the form can be chosen", "All 64 answers could be read", "Known idea, our code", L("Test", "2026-12-24_json_download_documents.md")],
        ["**Questions about a document.** Finds the passages by their telling words, without a second model", "The right passage was among those given for 12 of 12 questions about a lease",
         "Known method (BM25), our code", L("Test", "2026-12-24_json_download_documents.md")],
        ["**Doubting the question.** When half of a question's words, or a number in it, are missing from the passages, the model may say that the text has no answer, and the app can show a hint",
         "Made-up answers without a hint: 19 of 72, instead of 47; costs 3 of 85 right answers", "Ours", L("Test", "2026-12-25_document_answers.md")],
    ]),
    ("h3", "Tried and left out"),
    ("list", [
        "**Coarser rounding in the prompt kernels:** accuracy loss would have grown from 0.16 to 0.52%, too much for a guessed 10% of speed. " + L("Numbers", "2026-12-25_prompt_speed.md"),
        "**Wide matrices in parts that fit the first cache:** no gain with 64 tokens, slower with 512. " + L("Numbers", "2026-12-25_prompt_speed.md"),
        "**Unpacking the weights once for 8 tokens at a time (Q4_K):** 4 to 7% faster on a fast core alone, 2 to 4% slower in the whole model with the small cores helping. " + L("Numbers", "2026-12-25_prompt_cores.md"),
        "**Slowing down by Android's heat signal:** on this phone the signal does not see the slowdown. " + L("Numbers", "2026-12-16_thermal_signals.md"),
        "**Using how sure the model is of its words to find made-up answers:** worked for Llama, hardly for Gemma, and added nothing to counting words. " + L("Numbers", "2026-12-25_document_answers.md"),
        "**Asking the model afterwards whether the text has the answer:** no better than counting words, and it needs a second pass. " + L("Numbers", "2026-12-25_document_answers.md"),
    ]),

    ("h2", "trust", "How we know it is right"),
    ("list", [
        "**Checked against Hugging Face**, the usual reference: same text for SmolLM2 and Qwen 2.5 0.5B. For Llama 3.2 and Gemma 3 the check used "
        "their first layers, because the full reference did not fit in our PC's memory.",
        "**Phone and PC give identical text**, token by token, for Llama 3.2 1B and Gemma 3 1B in the latest test.",
        "**88,194 automatic checks** passed on the PC with the latest engine change. GitHub runs them after every change too, also on an ARM "
        "machine with the same kernels as on the phone (88,671 checks).",
    ]),

    ("h2", "limits", "What is missing"),
    ("list", [
        "**One phone.** Everything was measured on a Moto G54 with 12 GB of memory. A 4 GB phone, the kind TikauRT is meant for, has not been tested.",
        "**The memory governor is unproven in real use.** On this phone Android always acted before it had to.",
        "**The library is new.** Version 0.1.0 came out on Maven Central on 25 December 2026, and we do not know of an app by others that uses it yet.",
        "**Small models make mistakes.** Models of this size give wrong answers, also about a document they were given.",
        "**Background kills still happen.** An app cannot forbid Android to close it. TikauRT makes sure the answer goes on afterwards.",
    ]),

    ("h2", "setup", "How we measured"),
    ("p", "Moto G54 5G (Dimensity 7020: two Cortex-A78 and six Cortex-A55 cores), 12 GB of memory, Android 15. TikauRT and llama.cpp (version cc08aba) ran the same "
          "model, with 2 threads on the two fast cores. For TikauRT the file was packed beforehand, which changes only the order of the bytes. "
          "llama.cpp's 1,031 MB with Qwen comes from a run with 4 threads, which changes private memory very little. "
          "The faster prompt code of 25 December came after the memory comparison and " + L("adds 1 to 5 MB", "2026-12-25_app_stress.md") + ". "
          "Speeds move by 5 to 10% with the phone's temperature. Every run, with its raw data, is in "
          "[bench/results](../bench/results/). Speeds are in tokens per second (tok/s); a token is a word or part of one."),
    ("h2", "results", "All results"),
    ("p", "Every test has its own page, also the ones that went against us."),
    ("list", all_results()),
    ("p", "TikauRT is made by [Vedant Jadhav](https://vedantjadhav-ai.vercel.app). As of 25 December 2026. This page is made by `scripts/make_overview.py`; change the text there, not here."),
]


# ------------------------------------------------------------------------------------------------------------------ output

def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)


def html_table(caption, head, rows, hide=False):
    labels = ";".join(f"--l{i + 1}:'{h}'" for i, h in enumerate(head))
    out = [f'<div class="table" tabindex="0" role="region" aria-label="{esc(caption)}"><table style="{esc(labels)}">',
           f'<caption{" class=hide" if hide else ""}>{esc(caption)}</caption><thead><tr>',
           "".join(f'<th scope="col">{inline(h)}</th>' for h in head), "</tr></thead><tbody>"]
    for r in rows:
        out.append(f'<tr><th scope="row">{inline(r[0])}</th>' + "".join(f"<td>{inline(c)}</td>" for c in r[1:]) + "</tr>")
    return "".join(out) + "</tbody></table></div>"


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(h or " " for h in head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


CSS = """
:root { color-scheme: light dark; %(light)s;
  @media (prefers-color-scheme: dark) { %(dark)s } }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 1.5rem; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body { margin: 0; background: var(--page); color: var(--ink); font: 1rem/1.6 %(font)s; }
a { color: var(--link); }
:focus-visible { outline: 2px solid var(--ours); outline-offset: 2px; }
.wrap { max-width: 74rem; margin: 0 auto; padding: 0 1.25rem 4rem; }
header { padding: 3.5rem 0 .5rem; max-width: 46rem; }
h1 { font-size: 2.75rem; line-height: 1.1; margin: 0; letter-spacing: -.02em; }
header .sub { font-size: 1.25rem; color: var(--ink2); margin: .5rem 0 0; }
h2 { font-size: 1.6rem; line-height: 1.25; margin: 3.5rem 0 .75rem; letter-spacing: -.01em; text-wrap: balance; }
h3 { font-size: 1.1rem; margin: 2.25rem 0 .5rem; }
section:focus { outline: none; }
p, li { max-width: 44rem; }
li { margin: .5rem 0; }
ul { padding-left: 1.2rem; }
code { font: .875em ui-monospace, Consolas, monospace; background: var(--box); padding: .1em .3em; border-radius: 4px; overflow-wrap: anywhere; }
nav ul { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: .25rem 1.25rem; }
nav li { margin: 0; }
nav a { display: inline-block; padding: .3rem 0; color: var(--ink2); text-decoration: none; }
nav a:hover { color: var(--ink); text-decoration: underline; }
nav a.now { color: var(--ink); font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(11.5rem, 1fr)); gap: 1px; background: var(--grid);
  border: 1px solid var(--grid); border-radius: 10px; overflow: hidden; margin: 2rem 0 1rem; }
.tile { background: var(--surface); padding: 1.1rem 1.2rem; }
.tile b { display: block; font-size: 2rem; line-height: 1.15; font-weight: 650; letter-spacing: -.01em; }
.tile span { display: block; line-height: 1.4; margin-top: .3rem; }
.tile small { display: block; color: var(--ink2); margin-top: .35rem; font-size: .85rem; line-height: 1.4; }
.note { color: var(--ink2); font-size: .925rem; }
figure { margin: 1rem 0 2rem; background: var(--surface); border: 1px solid var(--grid); border-radius: 10px; padding: 1.1rem 1.2rem; }
.scroll { overflow-x: auto; }
.viz { display: block; width: 100%%; height: auto; }
figcaption { color: var(--ink2); font-size: .925rem; line-height: 1.5; margin-top: .9rem; max-width: 46rem; }
details { margin-top: .6rem; font-size: .925rem; }
summary { cursor: pointer; color: var(--link); padding: .2rem 0; }
.table { overflow-x: auto; container-type: inline-size; margin: 1rem 0 1.5rem; }
table { border-collapse: collapse; width: 100%%; font-size: .95rem; line-height: 1.5; font-variant-numeric: tabular-nums; }
caption { position: absolute; clip-path: inset(50%%); width: 1px; height: 1px; overflow: hidden; white-space: nowrap; }
th, td { text-align: left; vertical-align: top; padding: .65rem 1rem .65rem 0; border-bottom: 1px solid var(--grid); }
thead th { color: var(--ink2); font-weight: 500; font-size: .875rem; border-bottom-color: var(--axis); }
tbody th { font-weight: 400; min-width: 11rem; }
@container (width < 560px) {
  table, tbody, tr, th, td { display: block; }
  thead { display: none; }
  tr { border-bottom: 1px solid var(--axis); padding: .7rem 0; }
  th, td { border: 0; padding: .15rem 0; }
  tbody th:empty { display: none; }
  td::before { color: var(--ink2); }
  td:nth-child(2)::before { content: var(--l2) ": "; } td:nth-child(3)::before { content: var(--l3) ": "; }
  td:nth-child(4)::before { content: var(--l4) ": "; } td:nth-child(5)::before { content: var(--l5) ": "; }
}
.mark { outline-offset: 2px; } .mark:hover, .mark:focus { filter: brightness(1.12); }
#tip { position: fixed; z-index: 9; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--axis);
  border-radius: 8px; padding: .45rem .65rem; font-size: .85rem; line-height: 1.45; box-shadow: 0 4px 14px rgb(0 0 0 / .16); max-width: 17rem; }
#tip b { font-size: .95rem; } #tip i { display: inline-block; width: 14px; height: 2px; vertical-align: middle; margin-right: .4rem; }
#tip div + div { margin-top: .1rem; } #tip span { color: var(--ink2); }
@media (min-width: 64rem) {
  .cols { display: grid; grid-template-columns: 11rem minmax(0, 1fr); gap: 3rem; }
  nav { position: sticky; top: 2rem; align-self: start; margin-top: 3.9rem; }
  nav ul { flex-direction: column; gap: 0; }
}
@media (max-width: 63.99rem) { nav { margin-top: 1.5rem; } }
@media print { nav { display: none; } figure, tr { break-inside: avoid; } }
"""

JS = """
const tip = document.getElementById('tip');
const place = (x, y) => { const r = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - r.width - 8)) + 'px';
  tip.style.top = (y + 16 + r.height > innerHeight ? y - r.height - 12 : y + 16) + 'px'; };
const row = (value, label, color) => { const d = document.createElement('div');
  if (color) { const k = document.createElement('i'); k.style.background = `var(--${color})`; d.append(k); }
  const b = document.createElement('b'); b.textContent = value; const s = document.createElement('span'); s.textContent = ' ' + label;
  d.append(b, s); return d; };
const hide = () => { tip.hidden = true; };
for (const m of document.querySelectorAll('.mark')) {
  const show = (x, y) => { tip.replaceChildren(row(m.dataset.v, m.dataset.l)); tip.hidden = false; place(x, y); };
  m.addEventListener('pointermove', e => show(e.clientX, e.clientY));
  m.addEventListener('pointerleave', hide);
  m.addEventListener('focus', () => { const r = m.getBoundingClientRect(); show(r.right, r.top); });
  m.addEventListener('blur', hide);
}
for (const svg of document.querySelectorAll('svg[data-series]')) {
  const d = JSON.parse(svg.dataset.series), hair = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  hair.setAttribute('class', 'axis'); svg.append(hair);
  let minute = 10;
  const at = t => { minute = Math.max(0, Math.min(d.max, t)); const x = d.left + minute / d.max * (d.right - d.left);
    hair.setAttribute('d', d.panels.map(p => `M${x} ${p[0]}V${p[1]}`).join('')); hair.style.display = '';
    const head = document.createElement('span'); head.textContent = `After ${minute.toFixed(1)} minutes`;
    const near = s => s.p.reduce((a, b) => Math.abs(b[0] - minute) < Math.abs(a[0] - minute) ? b : a);
    tip.replaceChildren(head, ...d.series.map(s => { const p = near(s);
      return row(`${p[1].toFixed(1)} / ${p[2].toFixed(1)} tok/s`, `${s.name}, writing / prompt`, s.c); }));
    tip.hidden = false; return x; };
  const off = () => { hide(); hair.style.display = 'none'; };
  svg.addEventListener('pointermove', e => { const r = svg.getBoundingClientRect(), k = svg.viewBox.baseVal.width / r.width;
    at(((e.clientX - r.left) * k - d.left) / (d.right - d.left) * d.max); place(e.clientX, e.clientY); });
  svg.addEventListener('pointerleave', off);
  svg.setAttribute('tabindex', '0');
  const key = t => { const x = at(t), r = svg.getBoundingClientRect(); place(r.left + x * r.width / svg.viewBox.baseVal.width, r.top + 40); };
  svg.addEventListener('focus', () => { if (svg.matches(':focus-visible')) key(minute); });
  svg.addEventListener('blur', off);
  svg.addEventListener('keydown', e => { const s = { ArrowLeft: -.5, ArrowRight: .5 }[e.key]; if (s) { e.preventDefault(); key(minute + s); } });
}
addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });
const links = [...document.querySelectorAll('nav a')];
const spy = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) for (const a of links) {
  const on = a.hash === '#' + e.target.id; a.classList.toggle('now', on); if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); }
}, { rootMargin: '-25% 0px -70% 0px' });
document.querySelectorAll('main section[id]').forEach(s => spy.observe(s));
"""


def main():
    os.makedirs(os.path.join(DOCS, "img"), exist_ok=True)
    md, ht, intro, nav, open_section = [], [], [], [], False
    for b in DOC:
        k = b[0]
        out = ht if open_section or k == "h2" else intro
        if k == "title":
            md.append(f"# {b[1]}\n\n**{b[2]}**")
            out.append(f'<header><h1>{b[1]}</h1><p class="sub">{b[2]}</p></header>')
        elif k in ("p", "note"):
            md.append(b[1])
            out.append(f'<p{" class=note" if k == "note" else ""}>{inline(b[1])}</p>')
        elif k == "h2":
            md.append(f"## {b[2]}")
            if open_section:
                out.append("</section>")
            open_section = True
            nav.append((b[1], b[2]))
            out.append(f'<section id="{b[1]}" tabindex="-1"><h2>{b[2]}</h2>')
        elif k == "h3":
            md.append(f"### {b[1]}")
            out.append(f"<h3>{b[1]}</h3>")
        elif k == "list":
            md.append("\n".join("- " + x for x in b[1]))
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in b[1]) + "</ul>")
        elif k == "tiles":
            md.append(md_table(["", "", ""], [[f"**{v}**", t, s] for v, t, s in b[1]]))
            out.append('<div class="tiles">' + "".join(f'<div class="tile"><b>{v}</b><span>{t}</span><small>{s}</small></div>' for v, t, s in b[1]) + "</div>")
        elif k == "table":
            md.append(md_table(b[2], b[3]))
            out.append(html_table(b[1], b[2], b[3]))
        elif k == "fig":
            s, caption, head, rows = b[1](), b[2], b[3], b[4]
            with open(os.path.join(DOCS, "img", f"tikaurt_{s.name}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(s.standalone())
            md.append(f"![{s.label}](img/tikaurt_{s.name}.svg)\n\n*{caption}*" + (f"\n\n{md_table(head, rows)}" if rows else ""))
            table = f"<details><summary>Show the numbers</summary>{html_table(s.label, head, rows)}</details>" if rows else ""
            out.append(f'<figure><div class="scroll">{s.inline()}</div><figcaption>{inline(caption)}</figcaption>{table}</figure>')
    ht.append("</section>")
    css = CSS % {"light": ";".join(f"--{k}:{v}" for k, v in LIGHT.items()), "dark": ";".join(f"--{k}:{v}" for k, v in DARK.items()), "font": FONT}
    page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<meta name="color-scheme" content="light dark">\n<title>TikauRT: the phone inference engine</title>\n'
            f"<style>{css}{SVG_CSS}</style>\n</head>\n<body>\n<div class=\"wrap\">\n" + "\n".join(intro) +
            '\n<div class="cols">\n<nav aria-label="On this page"><ul>' + "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in nav) +
            "</ul></nav>\n<main>\n" + "\n".join(ht) + f'\n</main>\n</div>\n</div>\n<div id="tip" role="status" hidden></div>\n<script type="module">{JS}</script>\n</body>\n</html>\n')
    with open(os.path.join(DOCS, "TikauRT.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    with open(os.path.join(DOCS, "TikauRT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(md) + "\n")
    # Every link into the repository must exist.
    for link in sorted(set(re.findall(r"\]\((\.\./[^)]+|img/[^)]+)\)", "\n".join(md)))):
        if not os.path.exists(os.path.join(DOCS, link)):
            raise SystemExit("missing: " + link)


if __name__ == "__main__":
    main()
