#!/usr/bin/env python3
"""Draws the benchmark chart of the README: docs/assets/bench-light.svg and bench-dark.svg.

  python docs/assets/bench_chart.py

The numbers are in DATA below and come from docs/performance.md; change them there and here
together, run this, and commit the two files. No dependencies. The two files differ in their
colours only, and the README picks one by the reader's colour scheme.

Each file paints its own background. A browser picks between the two by the colour scheme of the
operating system, GitHub paints its page by the theme chosen in its settings, and the two can
disagree: a transparent picture would then put light text on a white page. With its own surface
the picture stays readable there, and where the two agree the surface is the page's colour.
"""
from pathlib import Path

# milliseconds to transcribe one utterance: mean over the first 300 utterances of gs2_bench (3.7 s
# each) on a GCP c3-standard-8 (4 Sapphire Rapids cores), each at its fastest thread count: the
# engine at 8, NeMo 3.0.0 + PyTorch 2.15.0 at 4, in one session (2026-12-01, the median of three
# rounds)
DATA = [
    # model, size, this engine, NeMo
    ("typhoon-asr-edge", "33M parameters", 6.8, 51.8),
    ("typhoon-asr-realtime", "115M parameters", 13.4, 91.4),
]
SERIES = ("this engine", "NeMo + PyTorch, same CPU")

THEMES = {
    # the surface is the colour of GitHub's page in that scheme: #ffffff or #0d1117
    "light": {"surface": "#ffffff", "engine": "#257de0", "other": "#9c9c9c", "ink": "#191919", "ink2": "#666666", "axis": "#c2c2c2"},
    "dark": {"surface": "#0d1117", "engine": "#338ced", "other": "#666666", "ink": "#efefef", "ink2": "#9c9c9c", "axis": "#474747"},
}

W = 760
LEFT, RIGHT = 196, 84           # room for the model names, and for the value after the longest bar
BAR, GAP, GROUP = 20, 2, 30     # bar thickness, the gap between a pair, the space between models
TOP, BOTTOM = 50, 22           # the legend sits in the top band; the surface keeps a margin all round
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def bar(x, y, w, h, fill):
    """A bar that is square at the baseline and rounded (4 px) at its data end."""
    r = min(4, w)
    return (f'<path d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{fill}"/>')


def fmt(ms):
    return f"{ms:.0f} ms" if ms >= 20 else f"{ms:.1f} ms".replace(".0 ms", " ms")


def draw(theme):
    c = THEMES[theme]
    plot = W - LEFT - RIGHT
    top = max(nemo for *_, nemo in DATA)
    scale = plot / top
    pair = 2 * BAR + GAP
    H = TOP + len(DATA) * pair + (len(DATA) - 1) * GROUP + BOTTOM
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" font-family="{FONT}">',
        "<title>Time to transcribe one utterance: this engine against NeMo on the same CPU</title>",
        "<desc>" + "; ".join(f"{m} ({size}): this engine {fmt(e)}, NeMo {fmt(n)}" for m, size, e, n in DATA) + ". Lower is better.</desc>",
    ]
    out.append(f'<rect width="{W}" height="{H}" rx="6" fill="{c["surface"]}"/>')
    # legend: a swatch and a name per series, in the order of the bars
    x = LEFT
    for name, key in zip(SERIES, ("engine", "other")):
        out.append(f'<rect x="{x}" y="18" width="12" height="12" rx="2" fill="{c[key]}"/>')
        out.append(f'<text x="{x + 18}" y="28.5" font-size="13" fill="{c["ink2"]}">{name}</text>')
        x += 18 + 7.2 * len(name) + 26
    y = TOP
    for model, size, engine, nemo in DATA:
        mid = y + pair / 2
        out.append(f'<text x="{LEFT - 14}" y="{mid - 3}" font-size="14" font-weight="600" text-anchor="end" fill="{c["ink"]}">{model}</text>')
        out.append(f'<text x="{LEFT - 14}" y="{mid + 14}" font-size="12" text-anchor="end" fill="{c["ink2"]}">{size}</text>')
        we, wn = engine * scale, nemo * scale
        out.append(bar(LEFT, y, we, BAR, c["engine"]))
        out.append(f'<text x="{LEFT + we + 8:.1f}" y="{y + BAR / 2 + 4.5}" font-size="13" fill="{c["ink"]}"><tspan font-weight="600">{fmt(engine)}</tspan>'
                   f'<tspan fill="{c["ink2"]}" dx="8">{nemo / engine:.1f}× faster</tspan></text>')
        out.append(bar(LEFT, y + BAR + GAP, wn, BAR, c["other"]))
        out.append(f'<text x="{LEFT + wn + 8:.1f}" y="{y + BAR + GAP + BAR / 2 + 4.5}" font-size="13" fill="{c["ink"]}">{fmt(nemo)}</text>')
        y += pair + GROUP
    # the baseline the bars grow from
    out.append(f'<line x1="{LEFT - 0.5}" y1="{TOP - 8}" x2="{LEFT - 0.5}" y2="{H - BOTTOM + 8}" stroke="{c["axis"]}" stroke-width="1"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for theme in THEMES:
        (here / f"bench-{theme}.svg").write_text(draw(theme), encoding="utf-8")
        print("wrote", here / f"bench-{theme}.svg")
