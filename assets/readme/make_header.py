#!/usr/bin/env python3
"""Generate the README header banners (header.svg, header-mobile.svg).

Text is set with Typst (Lato) and embedded as outlined glyphs, so the SVGs
render identically on GitHub without web fonts. Requires `typst` on PATH and
the Lato font (pass its directory via LATO_DIR, default ~/.local/share/fonts).

    python3 assets/readme/make_header.py  (from the repo root)
"""
import math
import os
import random
import re
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.environ.get("LATO_DIR", os.path.expanduser("~/.local/share/fonts"))

NAVY = "#14293A"
WHITE = "#F4F7F8"
TEAL = "#4FB8A3"
ORANGE = "#E8874A"
GREY = "#A9B6BF"
PANEL = "#1C3549"

WORD = "anofox-statistics"
TAGLINE = "Statistical hypothesis tests, in Rust."
SUBLINE = "Parametric · Nonparametric · Resampling · Drift · Validated against R"
TITLE = "anofox-statistics · Statistical hypothesis tests, in Rust"
DESC = (
    "The anofox-statistics wordmark on navy with the line 'Statistical "
    "hypothesis tests, in Rust.' Beside it, a grid of eight small panels, one "
    "test each: two sample densities, a t distribution with its rejection "
    "tails, boxplots for a one-way ANOVA, a normal Q–Q plot, a bootstrap "
    "distribution with its interval, two ECDFs with the Kolmogorov–Smirnov "
    "gap, a correlation matrix and a mosaic plot of a contingency table."
)


# -------------------------------------------------------------- panels ----
def normal(t, mu, sd):
    return math.exp(-0.5 * ((t - mu) / sd) ** 2)


def p_twosample(X, Y, rnd):
    """Two-sample t-test: two densities and their means."""
    o = []
    for mu, c in ((0.38, TEAL), (0.62, ORANGE)):
        f = lambda t, mu=mu: 0.05 + 0.82 * normal(t, mu, 0.12)
        ts = [k / 40 for k in range(41)]
        o.append(f'<path d="{ribbon([(X(t), Y(f(t))) for t in ts], [(X(t), Y(0.05)) for t in ts])}" fill="{c}" fill-opacity="0.3"/>')
        o.append(stroke(curve(X, Y, f, 40), c, 1.8))
        o.append(f'<line x1="{X(mu):.1f}" y1="{Y(0.05):.1f}" x2="{X(mu):.1f}" y2="{Y(0.87):.1f}" stroke="{c}" stroke-dasharray="3 2"/>')
    return "".join(o)


def p_tails(X, Y, rnd):
    """Null t distribution, shaded rejection regions, observed statistic."""
    f = lambda t: 0.05 + 0.85 * (1 + ((t - 0.5) / 0.13) ** 2 / 4) ** -2.5
    tail = lambda a, b: ribbon([(X(a + (b - a) * k / 12), Y(f(a + (b - a) * k / 12))) for k in range(13)],
                               [(X(a + (b - a) * k / 12), Y(0.05)) for k in range(13)])
    return (
        f'<path d="{tail(0.0, 0.24)}" fill="{ORANGE}" fill-opacity="0.55"/>'
        f'<path d="{tail(0.76, 1.0)}" fill="{ORANGE}" fill-opacity="0.55"/>'
        + stroke(curve(X, Y, f, 40), TEAL, 1.8)
        + f'<line x1="{X(0.84):.1f}" y1="{Y(0.05):.1f}" x2="{X(0.84):.1f}" y2="{Y(0.6):.1f}" stroke="{WHITE}" stroke-width="1.6"/>'
        + f'<circle cx="{X(0.84):.1f}" cy="{Y(0.6):.1f}" r="2.6" fill="{WHITE}"/>'
    )


def p_anova(X, Y, rnd):
    """One-way ANOVA: boxplots for four groups, one shifted."""
    o = []
    for k, (med, iqr) in enumerate(((0.38, 0.14), (0.45, 0.12), (0.72, 0.13), (0.42, 0.16))):
        c = ORANGE if k == 2 else TEAL
        t = 0.125 + k * 0.25
        o.append(f'<line x1="{X(t):.1f}" y1="{Y(med - 1.9 * iqr):.1f}" x2="{X(t):.1f}" y2="{Y(med + 1.9 * iqr):.1f}" stroke="{c}" stroke-width="1.2"/>')
        o.append(box(X, Y, t - 0.08, med - iqr, t + 0.08, med + iqr, c, 0.45))
        o.append(f'<line x1="{X(t - 0.08):.1f}" y1="{Y(med):.1f}" x2="{X(t + 0.08):.1f}" y2="{Y(med):.1f}" stroke="{WHITE}" stroke-width="1.8"/>')
    return "".join(o)


def p_qq(X, Y, rnd):
    """Normal Q–Q plot: points on the line, heavier upper tail."""
    n = 22
    o = [stroke(curve(X, Y, lambda t: t, 2), GREY, 1.2, 0.7)]
    for k in range(n):
        t = 0.04 + 0.92 * k / (n - 1)
        v = t + rnd.gauss(0, 0.015) + (0.12 * (t - 0.8) / 0.2 if t > 0.8 else 0)
        o.append(dots([(X(t), Y(min(v, 1.02)))], ORANGE if t > 0.85 else TEAL, 2.2))
    return "".join(o)


def p_bootstrap(X, Y, rnd):
    """Bootstrap distribution with its percentile interval."""
    o, n = [], 18
    for k in range(n):
        t = (k + 0.5) / n
        h = 0.06 + 0.84 * normal(t, 0.52, 0.17) * (0.85 + 0.3 * rnd.random())
        inside = 0.2 <= t <= 0.84
        o.append(box(X, Y, k / n + 0.006, 0, (k + 1) / n - 0.006, min(h, 0.95), TEAL, 0.85 if inside else 0.3, 0.5))
    for t in (0.2, 0.84):
        o.append(f'<line x1="{X(t):.1f}" y1="{Y(0):.1f}" x2="{X(t):.1f}" y2="{Y(1):.1f}" stroke="{ORANGE}" stroke-width="1.4" stroke-dasharray="3 2"/>')
    return "".join(o)


def p_ecdf(X, Y, rnd):
    """Two ECDFs and the Kolmogorov–Smirnov distance between them."""
    o, curves = [], []
    for mu, c in ((0.4, TEAL), (0.58, WHITE)):
        xs = sorted(min(max(rnd.gauss(mu, 0.16), 0.01), 0.99) for _ in range(16))
        pts, prev = [(X(0), Y(0))], 0.0
        for i, x in enumerate(xs):
            pts += [(X(x), Y(prev)), (X(x), Y((i + 1) / len(xs)))]
            prev = (i + 1) / len(xs)
        pts.append((X(1), Y(1)))
        o.append(f'<path d="{poly(pts)}" fill="none" stroke="{c}" stroke-width="1.6" stroke-opacity="{0.85 if c == WHITE else 1}"/>')
        curves.append(xs)
    F = lambda xs, t: sum(x <= t for x in xs) / len(xs)
    tmax = max((k / 200 for k in range(201)), key=lambda t: abs(F(curves[0], t) - F(curves[1], t)))
    a, b = F(curves[0], tmax), F(curves[1], tmax)
    o.append(f'<line x1="{X(tmax):.1f}" y1="{Y(a):.1f}" x2="{X(tmax):.1f}" y2="{Y(b):.1f}" stroke="{ORANGE}" stroke-width="2.6"/>')
    return "".join(o)


def p_corr(X, Y, rnd):
    """Correlation matrix: lower triangle, colour by sign, opacity by |r|."""
    o, n = [], 6
    for i in range(n):
        for j in range(i + 1):
            r = 1.0 if i == j else rnd.uniform(-0.9, 0.9)
            c = TEAL if r >= 0 else ORANGE
            t0, v0 = j / n, 1 - (i + 1) / n
            o.append(box(X, Y, t0 + 0.01, v0 + 0.015, t0 + 1 / n - 0.01, v0 + 1 / n - 0.015, c, 0.15 + 0.85 * abs(r), 1))
    return "".join(o)


def p_mosaic(X, Y, rnd):
    """Mosaic plot of a 3×3 contingency table (chi-squared test)."""
    o, t = [], 0.0
    for w, shares in ((0.3, (0.5, 0.3, 0.2)), (0.42, (0.25, 0.35, 0.4)), (0.28, (0.15, 0.25, 0.6))):
        v = 0.0
        for s, c, op in zip(shares, (TEAL, WHITE, ORANGE), (0.8, 0.35, 0.8)):
            o.append(box(X, Y, t + 0.012, v + 0.015, t + w - 0.012, v + s - 0.015, c, op, 1))
            v += s
        t += w
    return "".join(o)


PANELS = [p_twosample, p_tails, p_anova, p_qq, p_bootstrap, p_ecdf, p_corr, p_mosaic]


# ---------------------------------------------------------------- text ----
def typst_svg(markup, size, color, weight="regular"):
    """Render one line of text with Typst; return (inner_svg, width, height) in pt."""
    src = (
        '#set page(width: auto, height: auto, margin: 0pt, fill: none)\n'
        f'#set text(font: "Lato", size: {size}pt, fill: rgb("{color}"), '
        f'weight: "{weight}", top-edge: "cap-height", bottom-edge: "descender")\n'
        f"{markup}\n"
    )
    with tempfile.TemporaryDirectory() as d:
        typ, out = os.path.join(d, "t.typ"), os.path.join(d, "t.svg")
        open(typ, "w").write(src)
        subprocess.run(
            ["typst", "compile", "--font-path", FONT_DIR, typ, out], check=True
        )
        svg = open(out).read()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    w, h = float(m.group(1)), float(m.group(2))
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg).strip()
    return svg, w, h


def place(svg, w, h, x, y):
    """Position a Typst SVG with its top-left corner at (x, y)."""
    return re.sub(
        r"<svg ",
        f'<svg x="{x:.1f}" y="{y:.1f}" ',
        re.sub(r' (width|height)="[^"]*pt"', "", svg, count=2),
        count=1,
    ).replace("<svg ", f'<svg width="{w:.1f}" height="{h:.1f}" ', 1)


def fit_typst(markup, size, color, weight, max_w):
    """typst_svg, shrunk so the line is at most max_w wide."""
    svg, w, h = typst_svg(markup, size, color, weight)
    if w > max_w:
        svg, w, h = typst_svg(markup, size * max_w / w, color, weight)
    return svg, w, h


def text_block(x, y, mobile):
    s = 0.82 if mobile else 1.0
    max_w = 532 if mobile else 480
    word, ww, wh = fit_typst(
        f'{WORD}#text(fill: rgb("{ORANGE}"))[.]', 64 * s, WHITE, "bold", max_w
    )
    tag, tw, th = fit_typst(TAGLINE, 23 * s, TEAL, "regular", max_w)
    parts = [place(word, ww, wh, x, y), place(tag, tw, th, x, y + wh + 12 * s)]
    if not mobile:
        sub, sw, sh = fit_typst(SUBLINE, 16, GREY, "regular", max_w)
        parts.append(place(sub, sw, sh, x, y + wh + 12 + th + 12))
    return "".join(parts)


# ------------------------------------------------------------- graphic ----
def smooth_path(pts):
    """Catmull-Rom through pts as cubic Béziers."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def ribbon(upper, lower):
    d = smooth_path(upper)
    d += f" L{lower[-1][0]:.1f},{lower[-1][1]:.1f}"
    d += smooth_path(lower[::-1])[len(f"M{lower[-1][0]:.1f},{lower[-1][1]:.1f}"):]
    return d + " Z"


def graphic(x0, x1, y0, y1, cols=4, rows=2, seed=7):
    """A grid of small panels, one PANELS entry each (a mini gallery)."""
    rnd = random.Random(seed)
    gap = 12
    pw = (x1 - x0 - gap * (cols - 1)) / cols
    ph = (y1 - y0 - gap * (rows - 1)) / rows
    panels = PANELS
    out = []
    for k, draw in enumerate(panels[: cols * rows]):
        px = x0 + (k % cols) * (pw + gap)
        py = y0 + (k // cols) * (ph + gap)
        out.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3" fill="{PANEL}"/>')
        for i in range(1, 4):
            gx = px + pw * i / 4
            gy = py + ph * i / 4
            out.append(f'<line x1="{gx:.1f}" y1="{py:.1f}" x2="{gx:.1f}" y2="{py + ph:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
            out.append(f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px + pw:.1f}" y2="{gy:.1f}" stroke="{WHITE}" stroke-opacity="0.06"/>')
        m = 8  # inner margin
        X = lambda t, px=px: px + m + t * (pw - 2 * m)
        Y = lambda v, py=py: py + ph - m - v * (ph - 2 * m)
        out.append(draw(X, Y, rnd))
    return "".join(out)


def curve(X, Y, f, n=30):
    return smooth_path([(X(k / n), Y(f(k / n))) for k in range(n + 1)])


def stroke(d, c, w=1.6, op=1.0):
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-opacity="{op}" stroke-linejoin="round"/>'


def dots(pts, c, r=2.2, op=1.0):
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" fill-opacity="{op}"/>' for x, y in pts)


def hline(X, Y, v, c=GREY, op=0.5, dash="3 3"):
    return f'<line x1="{X(0):.1f}" y1="{Y(v):.1f}" x2="{X(1):.1f}" y2="{Y(v):.1f}" stroke="{c}" stroke-opacity="{op}" stroke-dasharray="{dash}"/>'


def box(X, Y, t0, v0, t1, v1, c, op=1.0, rx=1.5, extra=""):
    """Rectangle spanning (t0, v0)–(t1, v1) in panel units."""
    x, y = X(t0), Y(max(v0, v1))
    w, h = X(t1) - X(t0), abs(Y(v0) - Y(v1))
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{c}" fill-opacity="{op}"{extra}/>'


def poly(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


# ---------------------------------------------------------------- page ----
def banner(width, height, mobile):
    if mobile:
        gx0, gx1, gy0, gy1 = 34, 566, 132, 298
        text = text_block(34, 34, True)
    else:
        gx0, gx1, gy0, gy1 = 570, 1166, 28, 228
        text = text_block(66, 66, False)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="title description"><title id="title">{TITLE}</title>'
        f'<desc id="description">{DESC}</desc>'
        f'<rect width="{width}" height="{height}" fill="{NAVY}"/>'
        f'{graphic(gx0, gx1, gy0, gy1)}{text}</svg>\n'
    )


if __name__ == "__main__":
    for name, (w, h, mobile) in {
        "header.svg": (1200, 256, False),
        "header-mobile.svg": (600, 318, True),
    }.items():
        with open(os.path.join(HERE, name), "w") as fh:
            fh.write(banner(w, h, mobile))
        print("wrote", name)
