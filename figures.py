"""Render the numerical results as self-contained monochrome SVG plots."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import rank
import spirals

ROOT = Path(__file__).resolve().parent
W = 1440


def raster(field, left, top, size):
    """Encode a scalar field with black = 0 and white = 1."""
    stream = BytesIO()
    data = np.rint(np.clip(field, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(data).save(stream, format="PNG")
    pixels = b64encode(stream.getvalue()).decode()
    return (f'<image x="{left}" y="{top}" width="{size}" height="{size}" '
            f'xlink:href="data:image/png;base64,{pixels}"/>')


def text(x, y, words, size=27, anchor="start", style=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'{style}>{words}</text>')


def header(number, title, method, height):
    marks = "".join(f"M{1276+6*i} 29v40" for i in range(22) if i % 7 not in (1, 4))
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {W} {height}" width="{W}" height="{height}">',
        f'<title>{title} / {method}</title>',
        '<style>.scan{animation:sweep 9s linear infinite}'
        '@keyframes sweep{from{transform:translateX(0)}to{transform:translateX(1350px)}}'
        '@media(prefers-reduced-motion:reduce){.scan{animation:none}}</style>',
        f'<rect width="{W}" height="{height}" fill="#080808"/>',
        '<rect width="1440" height="98" fill="#e9e9e7"/>',
        '<g font-family="monospace" fill="#090909">',
        '<path d="M0 0H157L121 98H0Z"/>',
        text(66, 67, number, 52, "middle", 'fill="white" font-weight="bold"'),
        text(184, 68, title, 55, style='font-family="Arial, sans-serif" font-weight="900" '
             'font-style="italic" letter-spacing="-2"'),
        text(1230, 60, method, 30, "end", 'letter-spacing="2"'),
        f'<path d="{marks}" stroke="black" stroke-width="5"/>',
        '</g><g fill="#e9e9e7" font-family="monospace">',
        '<path d="M38 107H1402" stroke="#626262" stroke-width="2"/>',
        '<path class="scan" d="M38 107h22" stroke="white" stroke-width="5"/>'
    ]


def corners(x, y, size):
    d = "".join(f"M{a} {b}h{c}M{a} {b}v{d}" for a, c in ((x, 19), (x+size, -19))
                for b, d in ((y, 19), (y+size, -19)))
    return f'<path d="{d}" stroke="#bfbfbf" stroke-width="2"/>'


def save(name, parts):
    (ROOT / name).write_text("\n".join(parts + ["</g></svg>"]) + "\n", encoding="utf8")


def boundary(weights, n=576):
    axis = np.linspace(-1.14, 1.14, n)
    xx, yy = np.meshgrid(axis, axis[::-1])
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    z = np.vstack([spirals.forward(chunk, weights)[-1]
                   for chunk in np.array_split(grid, 32)]).reshape(n, n)
    # Contour bands show model confidence. The bright seam is the zero-logit line.
    scale = np.max(np.abs(z))
    a = z / scale
    dy, dx = np.gradient(a)
    g = np.maximum(0.0001, np.hypot(dx, dy))
    seam = np.clip(2.7 - np.abs(a) / g, 0, 1)
    contour = np.clip(1.3 - np.abs(a - np.round(10*a)/10) / g, 0, 1)
    screen = (np.sin(182*xx+70*yy) * np.cos(182*yy-70*xx) > 0.2)
    return 0.018 + (a > 0) * (0.16 + 0.26*screen) + 0.34 * contour + 0.96 * seam


def plot_spirals():
    parts = header("01", "TWO SPIRALS", "NEURAL NETWORK", 596)
    x, y = spirals.sample(12)
    for left, (step, _, weights) in zip((42, 512, 982), spirals.train()):
        size = 416
        parts.extend([raster(boundary(weights), left, 131, size), corners(left, 131, size)])
        for (u, v), label in zip(x, y.ravel()):
            a = left + size * (u + 1.14) / 2.28
            b = 131 + size * (1.14 - v) / 2.28
            color = "#090909" if label else "#fff"
            outline = "#fff" if label else "#090909"
            parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{color}" '
                         f'stroke="{outline}" stroke-width="1.6"/>')
        parts.append(text(left + 208, 581, f"STEP {step:03d}", 28, "middle"))
    save("spirals.svg", parts)


def plot_disc():
    parts = header("03", "LOW RANK", "SINGULAR VALUES", 498)
    for left, (k, _, field) in zip((38, 390, 742, 1094), rank.approximations(rank.matrix())):
        parts.extend([raster(field, left, 134, 308), corners(left, 134, 308),
                      text(left + 154, 480, f"RANK {k:02d}", 28, "middle")])
    save("disc.svg", parts)


if __name__ == "__main__":
    plot_spirals()
    save("audio.svg", header("02", "ODD HIT", "NEAREST NEIGHBORS", 116))
    plot_disc()
