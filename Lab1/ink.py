"""Splatoon-inspired look of the page: two team inks, splats, stickers and ink gauges.

Everything is drawn here (CSS and SVG). No logo, character or font from the game.
"""
import html
import math
import random
from urllib.parse import quote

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


def _uri(svg):
    svg = svg.replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return "url('data:image/svg+xml,%s')" % quote(svg)


def drips(color, seed, width=700, style=''):
    """Ink running down from a straight top edge."""
    rnd = random.Random(seed)
    x, d = 0, 'M0 0H%d' % width
    cols = []
    while x < width:
        w = rnd.uniform(20, 44)
        cols.append((x, min(x + w, width), rnd.choice((10, 14, 20, 34, 52))))
        x += w
    d += 'V8'
    for x0, x1, h in reversed(cols):
        m, q = (x0 + x1) / 2, (x1 - x0) / 4
        d += 'Q%.0f 8 %.0f %d' % (x1 - q / 2, m + q, h) + 'Q%.0f %d %.0f %d' % (m, h + 12, m - q, h) \
            + 'Q%.0f 8 %.0f 8' % (x0 + q / 2, x0)
    return ('<svg class="drips" aria-hidden="true" viewBox="0 0 %d 66" preserveAspectRatio="none" fill="%s" '
            'style="%s"><path d="%sZ"/></svg>') % (width, color, style, d)


def css(a, b, seed=0):
    walls = ', '.join((
        _uri(splat(a, seed + 11, 420)) + ' left -190px bottom -120px / 420px no-repeat',
        _uri(splat(b, seed + 12, 360)) + ' right -150px top 90px / 360px no-repeat',
        _uri(splat(b, seed + 13, 150)) + ' left 70px bottom 250px / 150px no-repeat',
        _uri(splat(a, seed + 14, 190)) + ' right 60px bottom 30px / 190px no-repeat'))
    dots = 'radial-gradient(%s 1.6px, transparent 1.8px) 0 0 / 16px 16px' % PANEL
    return '''<style>
[data-testid="stMain"] { background: ''' + dots + '''; }
/* splats on the walls: only where there is room beside the text */
@media (min-width: 1280px) { [data-testid="stMain"] { background: ''' + walls + ', ' + dots + '''; } }
''' + '''
:root { --a: %s; --b: %s; --bg: %s; --panel: %s; --text: %s; --muted: %s; }
[data-testid="stHeader"] { background: transparent; }
.ink-hero { position: relative; overflow: hidden; border-radius: 26px 34px 22px 38px; background: var(--panel);
  padding: 4.6rem 1.6rem 2rem; margin-bottom: .8rem; border: 4px solid var(--text); }
.ink-hero svg { position: absolute; }
.ink-hero .drips { left: 0; top: 0; width: 100%%; height: 66px; transform-origin: top;
  animation: drip 1.1s cubic-bezier(.3, 1.3, .6, 1); }
.ink-hero h1 { position: relative; margin: 0; padding: 0; font-weight: 900; font-style: italic;
  font-size: clamp(2.1rem, 7.5vw, 3.7rem); line-height: .95; letter-spacing: -.03em; max-width: 90%%;
  color: var(--text); text-shadow: 3px 3px 0 var(--bg), 6px 6px 0 var(--b); transform: rotate(-3deg);
  transform-origin: left; }
.ink-hero p { position: relative; margin: 1.2rem 0 0; max-width: 60%%; color: var(--text); font-weight: 600; }
.ink-h { display: inline-block; background: var(--text); color: var(--bg); font-weight: 900; font-style: italic;
  font-size: 1.25rem; line-height: 1.2; padding: .3rem 1.4rem .35rem .9rem; margin: 1.2rem 0 .7rem;
  transform: rotate(-1.5deg); clip-path: polygon(0 8%%, 97%% 0, 100%% 30%%, 96%% 52%%, 99%% 78%%, 95%% 100%%, 2%% 94%%, 4%% 55%%); }
.stickers { display: flex; flex-wrap: wrap; gap: .8rem; margin: .4rem 0 1.1rem; }
.sticker { background: radial-gradient(circle at 22%% 18%%, #ffffff8c 0 5px, transparent 6px), var(--a); color: var(--bg);
  font-weight: 900; font-size: 1.2rem; padding: .35rem 1rem; border-radius: 14px 20px 12px 22px;
  border: 4px solid var(--text); box-shadow: 0 5px 0 #0009; transform: rotate(-3deg); overflow-wrap: anywhere;
  animation: pop .35s cubic-bezier(.3, 1.8, .5, 1) backwards; }
.sticker:nth-child(even) { transform: rotate(2deg); animation-delay: .08s; }
.sticker:nth-child(3n) { transform: rotate(-1deg); animation-delay: .16s; }
.sticker.true { background-color: var(--b); }
.gauge { display: grid; grid-template-columns: minmax(6rem, 10rem) 1fr 3.6rem; gap: .8rem;
  align-items: center; margin: .5rem 0; }
.gauge .name { overflow-wrap: anywhere; font-weight: 700; }
.gauge .val { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.gauge .tank, .turf { background: var(--panel); border: 2px solid var(--text); border-radius: 10px; overflow: hidden; }
.gauge .tank { height: 22px; }
.gauge .fill { background: linear-gradient(#ffffff59 0 4px, transparent 5px), var(--a); height: 100%%;
  border-radius: 0 9px 9px 0; animation: fill .7s cubic-bezier(.2, 1.2, .5, 1); transform-origin: left; }
.result { margin: .4rem 0 1rem; }
.result .call { display: inline-block; font-weight: 900; font-style: italic; font-size: 2.6rem; line-height: 1.1;
  letter-spacing: -.03em; text-shadow: 3px 3px 0 var(--bg), 5px 5px 0 var(--ink); transform: rotate(-2deg);
  animation: pop .45s cubic-bezier(.3, 1.8, .5, 1) backwards; }
.turf { display: flex; height: 40px; margin: .7rem 0 .4rem; }
.turf div { display: flex; align-items: center; padding: 0 .8rem; color: var(--bg); font-weight: 900; white-space: nowrap;
  animation: fill .8s ease-out; }
.turf .won { background: var(--a); transform-origin: left; }
.turf .lost { background: var(--b); justify-content: flex-end; margin-left: auto; transform-origin: right; }
@keyframes fill { from { transform: scaleX(0); } }
@keyframes pop { from { scale: 0; } }
@keyframes drip { from { transform: scaleY(0); } }
.why { margin: .2rem 0 1rem; line-height: 2.1; }
.why span { padding: .2rem .4rem; border-radius: 8px; }
button[role="tab"], [data-testid="stTab"] { font-weight: 800; }
[data-testid="stSidebar"] { border-right: 4px solid var(--a); }
div.stButton > button, div.stDownloadButton > button { border-radius: 14px 20px 12px 22px; font-weight: 800;
  border-width: 2px; transition: transform .15s cubic-bezier(.3, 1.8, .5, 1); }
div.stButton > button:hover, div.stDownloadButton > button:hover { border-color: var(--a); color: var(--text); transform: rotate(-1.5deg) scale(1.04); }
div.stButton > button:active { transform: scale(.95); }
div.stButton > button[kind="primary"] { background: var(--a); color: var(--bg); border-color: var(--a); }
div.stButton > button[kind="primary"]:hover { background: var(--b); border-color: var(--b); color: var(--bg); }
div.stButton > button[kind="primary"]:disabled { background: var(--panel); border-color: var(--panel); color: var(--muted); }
@media (max-width: 640px) {
  .ink-hero .splash { display: none; }
  .ink-hero h1, .ink-hero p { max-width: 100%%; }
  .gauge { grid-template-columns: 6rem 1fr 3.2rem; gap: .5rem; }
}
@media (prefers-reduced-motion: reduce) { .ink-hero .drips, .sticker, .gauge .fill, .result .call, .turf div { animation: none; }
  div.stButton > button, div.stDownloadButton > button { transition: none; } }
</style>''' % (a, b, BG, PANEL, TEXT, MUTED)


def hero(a, b, title, subtitle, seed=0):
    return ('<div class="ink-hero"><span class="splash">%s%s</span>%s<h1>%s</h1><p>%s</p></div>' % (
        splat(b, seed + 2, 230, 'right:-40px;bottom:-70px'),
        splat(a, seed + 3, 90, 'right:165px;bottom:14px'),
        drips(a, seed + 5), html.escape(title), html.escape(subtitle)))


def match_result(found, total):
    """End-of-match screen: the share of the true tags that the model suggested."""
    call, ink = (('Victoire !', 'a') if found == total else ('Défaite...', 'b') if not found else ('Match serré', 'a'))
    won = 100 * found / total
    bar = ''
    if found:
        bar += '<div class="won" style="width:%.1f%%">%.0f %%</div>' % (won, won)
    if found < total:
        bar += '<div class="lost" style="width:%.1f%%">%.0f %%</div>' % (100 - won, 100 - won)
    return ('<div class="result"><div class="call" style="--ink:var(--%s)">%s</div><div class="turf">%s</div>'
            '%d vrai%s tag%s sur %d trouvé%s par le modèle</div>') % (
        ink, call, bar, found, 's' if found > 1 else '', 's' if found > 1 else '', total, 's' if found > 1 else '')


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
