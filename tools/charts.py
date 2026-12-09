"""Draws the neoncoder vs llama.cpp comparison charts as SVG (light + dark).

Usage: python3 tools/charts.py docs/benchmarks.json docs/images
Input: {"machine": str, "models": [{"name", "params_b", "neoncoder": {"pp", "pp_sd",
"tg", "tg_sd"}, "llamacpp": {...}}]}, models ordered by size.
"""
import json
import math
import os
import sys

THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "series": {"neoncoder": "#257de0", "llamacpp": "#f47230"}},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333",
             "series": {"neoncoder": "#338ced", "llamacpp": "#e76624"}},
}
ENGINES = [("neoncoder", "neoncoder"), ("llamacpp", "llama.cpp")]
METRICS = [("pp", "Prompt processing (pp512)"), ("tg", "Generation (tg128)")]
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def nice_max(v):
    """Smallest 1/2/2.5/5 x 10^k at or above v, for clean axis ticks."""
    if v <= 0:
        return 1
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= v:
            return m * e
    return 10 * e


def fmt(v):
    return f"{v:,.0f}" if v >= 100 or float(v).is_integer() else f"{v:,.1f}"


def text(x, y, s, fill, size=12, anchor="start", weight=400):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" font-family="{FONT}">{s}</text>')


def bar_path(x, y0, w, h, r=4):
    """Column anchored on the baseline y0 with rounded top corners only."""
    if h <= 0:
        return ""
    r = min(r, w / 2, h)
    top = y0 - h
    return (f"M{x:.1f},{y0:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y0:.1f} Z")


def legend(t, x, y):
    out = []
    for key, label in ENGINES:
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{t["series"][key]}"/>')
        out.append(text(x + 15, y, label, t["text"], 12))
        x += 30 + 7 * len(label)
    return "".join(out)


def axis_grid(t, x0, x1, y0, top, vmax):
    out = []
    for i in range(5):
        v = vmax * i / 4
        y = y0 - (y0 - top) * i / 4
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(text(x0 - 8, y + 4, fmt(v), t["muted"], 11, "end"))
    return out


def bar_chart(data, t):
    models = data["models"]
    # Panels stacked vertically, ~80 px per model so bar values never collide.
    pw, ph, gap = max(420, 80 * len(models)), 300, 30
    W, H = pw + 40, 2 * ph + gap + 110
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="Tokens per second, neoncoder vs llama.cpp, per model">',
           f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
           text(20, 26, "Tokens per second by model (higher is better)", t["text"], 15, weight=600),
           legend(t, 20, 50)]
    for p, (metric, title) in enumerate(METRICS):
        ox, oy = 20, p * (ph + gap)
        x0, x1, y0, top = ox + 50, ox + pw, oy + 70 + ph - 40, oy + 100
        vmax = nice_max(max(m[e][metric] for m in models for e, _ in ENGINES) * 1.12)
        out.append(text(ox, oy + 86, title, t["text"], 13, weight=600))
        out += axis_grid(t, x0, x1, y0, top, vmax)
        slot = (x1 - x0) / len(models)
        bw = min(28, (slot - 24) / 2)
        for i, m in enumerate(models):
            cx = x0 + slot * (i + 0.5)
            for j, (e, _) in enumerate(ENGINES):
                v = m[e][metric]
                h = (y0 - top) * v / vmax
                bx = cx - bw - 1 + j * (bw + 2)
                out.append(f'<path d="{bar_path(bx, y0, bw, h)}" fill="{t["series"][e]}"><title>'
                           f'{m["name"]} {dict(ENGINES)[e]}: {fmt(v)} tok/s</title></path>')
                out.append(text(bx + bw / 2, y0 - h - 5, fmt(v), t["text"], 10, "middle"))
            label = (m["name"].split(" (")[0].replace("Qwen2.5-Coder-", "Q2.5 ").replace("Qwen3-", "Q3 ")
                     .replace("DeepSeek-Coder-", "DS ").replace("GLM-4-9B-0414", "GLM-4 9B"))
            out.append(text(cx, y0 + 16, label, t["muted"], 11, "middle"))
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke="{t["muted"]}" stroke-width="1"/>')
    out.append(text(20, H - 14, data["machine"], t["muted"], 11))
    out.append("</svg>")
    return "\n".join(out)


def line_chart(data, t):
    # One model family only: sizes of different families aren't comparable on one line.
    family = data["models"][0]["name"].split("-")[0]
    models = [m for m in data["models"] if m["name"].startswith(family)]
    pw, ph, gap = 420, 300, 40
    W, H = 2 * pw + gap + 40, ph + 120
    sizes = [m["params_b"] for m in models]
    lo, hi = math.log10(min(sizes)), math.log10(max(sizes))
    span = hi - lo or 1
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
           f'aria-label="Tokens per second versus model size, neoncoder vs llama.cpp">',
           f'<rect width="{W}" height="{H}" fill="{t["surface"]}"/>',
           text(20, 26, "Tokens per second vs model size, Qwen2.5-Coder (log scales)", t["text"], 15, weight=600),
           legend(t, 20, 50)]
    for p, (metric, title) in enumerate(METRICS):
        ox = 20 + p * (pw + gap)
        x0, x1, y0, top = ox + 50, ox + pw - 70, 70 + ph - 40, 100
        vals = [m[e][metric] for m in models for e, _ in ENGINES]
        ylo = 10 ** math.floor(math.log10(min(vals)))
        dec_hi = 10 ** math.floor(math.log10(max(vals)))
        yhi = next(dec_hi * k for k in (1, 2, 5, 10) if dec_hi * k >= max(vals))
        lspan = math.log10(yhi) - math.log10(ylo)

        def ypos(v):
            return y0 - (y0 - top) * (math.log10(v) - math.log10(ylo)) / lspan

        out.append(text(ox, oy + 86, title, t["text"], 13, weight=600))
        dec = ylo
        while dec <= yhi:
            for mul in (1, 2, 5):
                v = dec * mul
                if v > yhi:
                    break
                y = ypos(v)
                out.append(f'<line x1="{x0}" x2="{x1 + 50}" y1="{y:.1f}" y2="{y:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
                out.append(text(x0 - 8, y + 4, fmt(v), t["muted"], 11, "end"))
            dec *= 10
        xs = [x0 + 10 + (x1 - x0 - 20) * (math.log10(s) - lo) / span for s in sizes]
        for m, x in zip(models, xs):
            out.append(text(x, y0 + 16, f'{m["params_b"]:g}B', t["muted"], 11, "middle"))
        ends = []
        for e, label in ENGINES:
            pts = [(x, ypos(m[e][metric])) for m, x in zip(models, xs)]
            d = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}' for i, (x, y) in enumerate(pts))
            col = t["series"][e]
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
            for (x, y), m in zip(pts, models):
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col}" stroke="{t["surface"]}" '
                           f'stroke-width="2"><title>{m["name"]} {label}: {fmt(m[e][metric])} tok/s</title></circle>')
            ends.append([pts[-1][1], pts[-1][0], f"{label} {fmt(models[-1][e][metric])}"])
        # End labels closer than a line height get pushed apart around their midpoint.
        ends.sort()
        if ends[1][0] - ends[0][0] < 14:
            mid = (ends[0][0] + ends[1][0]) / 2
            ends[0][0], ends[1][0] = mid - 7, mid + 7
        for ly, lx, s in ends:
            out.append(text(lx + 10, ly + 4, s, t["text"], 11))
        out.append(f'<line x1="{x0}" x2="{x1 + 50}" y1="{y0}" y2="{y0}" stroke="{t["muted"]}" stroke-width="1"/>')
    out.append(text(20, H - 14, data["machine"], t["muted"], 11))
    out.append("</svg>")
    return "\n".join(out)


def main():
    data = json.load(open(sys.argv[1]))
    outdir = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    for theme, t in THEMES.items():
        for name, fn in (("tokens_per_model", bar_chart), ("tokens_vs_size", line_chart)):
            path = os.path.join(outdir, f"{name}_{theme}.svg")
            with open(path, "w") as f:
                f.write(fn(data, t))
            print(path)


if __name__ == "__main__":
    main()
