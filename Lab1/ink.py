"""Splatoon-inspired look of the page: two team inks, splats, stickers and ink gauges.

Everything is drawn here (CSS and SVG). No logo, character or font from the game.
"""
import html
import math
import random

BG, PANEL, TEXT, MUTED = '#15131F', '#221F30', '#F4F2FA', '#B9B4CC'

# (name, ink A, ink B): every ink keeps a contrast of at least 4.5 on BG and PANEL,
# and dark text (BG) stays readable on every ink.
TEAMS = [
    ('Jaune vs Violet', '#EAFF3D', '#8F7BFF'),
    ('Rose vs Vert', '#FF5CA8', '#3DF26B'),
    ('Orange vs Bleu', '#FF8A2B', '#6F8DFF'),
    ('Turquoise vs Corail', '#19E3D0', '#FF6680'),
]


def splat(color, seed, size=200, style=''):
    """An ink splat: a blob with irregular arms, and a few droplets around it."""
    rnd = random.Random(seed)
    n, pts = 11, []
    for k in range(2 * n):
        a = math.pi * k / n
        r = rnd.uniform(62, 94) if k % 2 else rnd.uniform(36, 48)
        pts.append((100 + r * math.cos(a), 100 + r * math.sin(a)))
    mid = lambda p, q: ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    start = mid(pts[-1], pts[0])
    d = 'M%.0f %.0f' % start
    for k, p in enumerate(pts):
        d += 'Q%.0f %.0f %.0f %.0f' % (*p, *mid(p, pts[(k + 1) % len(pts)]))
    drops = ''
    for _ in range(5):
        a, r = rnd.uniform(0, 2 * math.pi), rnd.uniform(78, 92)
        drops += '<circle cx="%.0f" cy="%.0f" r="%.1f"/>' % (
            100 + r * math.cos(a), 100 + r * math.sin(a), rnd.uniform(2.5, 7))
    return ('<svg aria-hidden="true" viewBox="0 0 200 200" width="%d" height="%d" fill="%s" style="%s">'
            '<path d="%sZ"/>%s</svg>') % (size, size, color, style, d, drops)


def css(a, b):
    return '''<style>
:root { --a: %s; --b: %s; --bg: %s; --panel: %s; --text: %s; --muted: %s; }
[data-testid="stHeader"] { background: transparent; }
.ink-hero { position: relative; overflow: hidden; border-radius: 22px; background: var(--panel);
  padding: 2rem 1.6rem 1.8rem; margin-bottom: .6rem; }
.ink-hero svg { position: absolute; }
.ink-hero h1 { position: relative; margin: 0; padding: 0; font-weight: 900; font-style: italic;
  font-size: clamp(2rem, 7vw, 3.2rem); line-height: 1; letter-spacing: -.02em; max-width: 72%%;
  color: var(--text); }
.ink-hero p { position: relative; margin: .7rem 0 0; max-width: 62%%; color: var(--text); }
.ink-h { font-weight: 900; font-style: italic; font-size: 1.35rem; margin: 1rem 0 .5rem; }
.stickers { display: flex; flex-wrap: wrap; gap: .7rem; margin: .3rem 0 1rem; }
.sticker { background: var(--a); color: var(--bg); font-weight: 800; font-size: 1.1rem;
  padding: .3rem .8rem; border-radius: 12px 16px 10px 18px; border: 3px solid var(--text);
  transform: rotate(-2deg); overflow-wrap: anywhere; }
.sticker:nth-child(even) { transform: rotate(1.5deg); }
.sticker.true { background: var(--b); }
.gauge { display: grid; grid-template-columns: minmax(6rem, 10rem) 1fr 3.6rem; gap: .8rem;
  align-items: center; margin: .45rem 0; }
.gauge .name { overflow-wrap: anywhere; font-weight: 600; }
.gauge .val { text-align: right; font-variant-numeric: tabular-nums; }
.gauge .tank { background: var(--panel); border-radius: 4px; height: 16px; overflow: hidden; }
.gauge .fill { background: var(--a); height: 100%%; border-radius: 0 4px 4px 0;
  animation: fill .6s ease-out; transform-origin: left; }
@keyframes fill { from { transform: scaleX(0); } }
.why { margin: .2rem 0 1rem; line-height: 2.1; }
.why span { padding: .2rem .4rem; border-radius: 8px; }
div.stButton > button, div.stDownloadButton > button { border-radius: 14px 18px 12px 20px; font-weight: 700; }
div.stButton > button[kind="primary"] { background: var(--a); color: var(--bg); border-color: var(--a); }
div.stButton > button[kind="primary"]:hover { background: var(--b); border-color: var(--b); color: var(--bg); }
div.stButton > button[kind="primary"]:disabled { background: var(--panel); border-color: var(--panel); color: var(--muted); }
@media (max-width: 640px) {
  .ink-hero svg:nth-of-type(n+2) { display: none; }
  .ink-hero svg { transform: scale(.6); transform-origin: top right; }
  .ink-hero h1, .ink-hero p { max-width: 74%%; }
  .gauge { grid-template-columns: 6rem 1fr 3.2rem; gap: .5rem; }
}
@media (prefers-reduced-motion: reduce) { .gauge .fill { animation: none; } }
</style>''' % (a, b, BG, PANEL, TEXT, MUTED)


def hero(a, b, title, subtitle, seed=0):
    return ('<div class="ink-hero">%s%s%s<h1>%s</h1><p>%s</p></div>' % (
        splat(a, seed + 1, 250, 'right:-50px;top:-55px'),
        splat(b, seed + 2, 170, 'right:95px;bottom:-85px'),
        splat(a, seed + 3, 60, 'right:215px;top:14px'),
        html.escape(title), html.escape(subtitle)))


def heading(text):
    return '<div class="ink-h">%s</div>' % html.escape(text)


def stickers(tags, true=False):
    cls = 'sticker true' if true else 'sticker'
    return '<div class="stickers">%s</div>' % ''.join(
        '<span class="%s">%s</span>' % (cls, html.escape(t)) for t in tags)


def gauges(rows):
    """rows: (name, fraction of the tank, displayed value)."""
    return ''.join(
        '<div class="gauge" title="{n} : {v}"><span class="name">{n}</span><div class="tank">'
        '<div class="fill" style="width:{w:.1f}%"></div></div><span class="val">{v}</span></div>'.format(
            n=html.escape(n), v=html.escape(v), w=100 * min(max(f, 0), 1)) for n, f, v in rows)


def highlighted(words, weights, color):
    """Title words, inked in proportion to their influence. Negative influence is not inked."""
    top = max([w for w in weights if w > 0], default=0)
    out = []
    for word, w in zip(words, weights):
        alpha = w / top if top >= 0.01 and w > 0 else 0
        style = ''
        if alpha >= 0.08:
            # strong ink takes dark text, weak ink keeps the light text of the page
            style = 'background:%s%02x;color:%s' % (color, round(255 * (.7 + .3 * alpha if alpha > .55 else alpha * .5)),
                                                    BG if alpha > .55 else TEXT)
        out.append('<span style="%s" title="%+.0f points">%s</span>' % (style, 100 * w, html.escape(word)))
    return '<div class="why">%s</div>' % ' '.join(out)
