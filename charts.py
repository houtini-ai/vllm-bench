#!/usr/bin/env python3
# charts.py - static SVG charts from a vllm-bench results.csv
# Standard library only, Python 3.11+
#
#   python charts.py results/results.csv --out charts/
#
# Writes up to four SVGs: decode-ranking.svg, speed-vs-quality.svg (only when the
# CSV carries a tool_eval column with scores), concurrency.svg and efficiency.svg.
# Every axis starts at zero, every value is labelled in real <text>, and models on
# more than one GPU carry a hatch AND a "2 GPUs" label, never colour alone.

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

W = 800
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
BG = "#0f0f14"
TEXT = "#f4f4f5"
MUTED = "#a1a1aa"
GRID = "#26262e"
AXIS = "#52525b"
GREEN_A = "#10b981"
GREEN_B = "#84cc16"
PALE = "#d4d4d8"
CHAR_W = 6.4  # rough width of one 12px character, for layout only


# ---------------------------------------------------------------- data

@dataclass
class Row:
    label: str
    gpus: int
    short: float | None
    long: float | None
    conc: float | None
    watts: float | None
    tool: tuple[int, int] | None
    extra: dict[str, str] = field(default_factory=dict)


def num(v: str | None) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def frac(v: str | None) -> tuple[int, int] | None:
    # "n/a" (no tool parser) and blanks are not scores; only "a/b" counts.
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", v or "")
    if not m or int(m.group(2)) == 0:
        return None
    return int(m.group(1)), int(m.group(2))


def ctx_value(name: str) -> int:
    # decode_ctx0 / decode_ctx4k / decode_ctx16k / decode_ctx8192 -> token count
    raw = name[len("decode_ctx"):]
    if raw.endswith("k"):
        return int(float(raw[:-1]) * 1024)
    try:
        return int(raw)
    except ValueError:
        return 10**9


def ctx_name(col: str) -> str:
    n = ctx_value(col)
    if n == 0:
        return "short prompt"
    return f"{n // 1024}k" if n % 1024 == 0 else f"{n}"


@dataclass
class Table:
    rows: list[Row]
    short_col: str | None
    long_col: str | None
    conc_col: str | None
    has_tool: bool


def load(path: Path) -> Table:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        raw = list(reader)
    decode_cols = sorted((c for c in cols if c.startswith("decode_ctx")), key=ctx_value)
    short_col = decode_cols[0] if decode_cols else None
    long_col = decode_cols[-1] if len(decode_cols) > 1 else None
    conc_cols = sorted(c for c in cols if c.startswith("conc") and c.endswith("_agg"))
    conc_col = conc_cols[0] if conc_cols else None
    rows: list[Row] = []
    for r in raw:
        short = num(r.get(short_col)) if short_col else None
        if short is None:  # failed or errored presets have no speed to chart
            continue
        gpus = len([g for g in (r.get("gpus") or "").split(",") if g.strip()]) or 1
        rows.append(Row(
            label=(r.get("label") or r.get("preset") or r.get("model") or "?").strip(),
            gpus=gpus,
            short=short,
            long=num(r.get(long_col)) if long_col else None,
            conc=num(r.get(conc_col)) if conc_col else None,
            watts=num(r.get("power_w_median")),
            tool=frac(r.get("tool_eval")),
            extra=r,
        ))
    has_tool = "tool_eval" in cols and any(r.tool for r in rows)
    return Table(rows, short_col, long_col, conc_col, has_tool)


# ---------------------------------------------------------------- svg helpers

def nice_ticks(vmax: float, target: int = 5) -> list[float]:
    if vmax <= 0:
        return [0, 1]
    raw = vmax / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    top = math.ceil(vmax / step) * step
    n = int(round(top / step))
    return [round(i * step, 10) for i in range(n + 1)]


def fmt(v: float) -> str:
    return f"{v:,.1f}" if v >= 1 else f"{v:.2f}"


def tick_fmt(v: float) -> str:
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:g}"


def t(x: float, y: float, s: str, size: int = 12, fill: str = TEXT, anchor: str = "start",
      weight: str = "normal", cls: str = "") -> str:
    c = f' class="{cls}"' if cls else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{c}>{escape(s)}</text>')


def open_svg(h: float, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h:.0f}" viewBox="0 0 {W} {h:.0f}" '
        f'role="img" aria-label="{escape(title, {chr(34): "&quot;"})}" font-family="{escape(FONT, {chr(34): "&quot;"})}">',
        f"<title>{escape(title)}</title>",
        "<defs>",
        f'<linearGradient id="g" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="{GREEN_A}"/>'
        f'<stop offset="1" stop-color="{GREEN_B}"/></linearGradient>',
        f'<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<line x1="0" y1="0" x2="0" y2="6" stroke="{BG}" stroke-width="2.4" stroke-opacity="0.75"/></pattern>',
        "</defs>",
        f'<rect width="{W}" height="{h:.0f}" fill="{BG}"/>',
        t(24, 36, title, 20, TEXT, weight="bold", cls="title"),
        t(24, 60, subtitle, 13, MUTED, cls="subtitle"),
    ]


def close_svg(parts: list[str], h: float, source: str) -> str:
    parts.append(t(24, h - 16, source, 11, MUTED, cls="source"))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def x_axis(parts: list[str], ticks: list[float], sx, y_top: float, y_bot: float, title: str) -> None:
    for v in ticks:
        x = sx(v)
        if v == 0:
            parts.append(f'<line class="axis-zero" x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" y2="{y_bot:.1f}" '
                         f'stroke="{AXIS}" stroke-width="1.2"/>')
        else:
            parts.append(f'<line x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" y2="{y_bot:.1f}" stroke="{GRID}"/>')
        parts.append(t(x, y_bot + 16, tick_fmt(v), 11, MUTED, "middle", cls="tick-zero" if v == 0 else "tick"))
    parts.append(t(sx(ticks[-1]), y_bot + 34, title, 11, MUTED, "end"))


def legend_swatch(parts: list[str], x: float, y: float, fill: str, hatch: bool, label: str) -> float:
    parts.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="14" height="10" fill="{fill}"/>')
    if hatch:
        parts.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="14" height="10" fill="url(#hatch)"/>')
    parts.append(t(x + 20, y, label, 12, MUTED))
    return x + 20 + len(label) * CHAR_W + 22


# ---------------------------------------------------------------- charts

LABEL_COL = 236
PLOT_X0 = LABEL_COL + 12
VALUE_ROOM = 118


def bar_frame(n_rows: int, row_h: float) -> tuple[float, float, float]:
    top = 104
    bottom = top + n_rows * row_h
    return top, bottom, bottom + 64


def decode_ranking(tb: Table, source: str) -> str:
    rows = sorted(tb.rows, key=lambda r: -(r.short or 0))
    row_h = 24
    top, bottom, h = bar_frame(len(rows), row_h)
    long_name = ctx_name(tb.long_col) if tb.long_col else None
    sub = "Single-stream decode, tok/s, " + ("bar = short prompt, white tick = " + long_name + "-token prompt"
                                             if long_name else "short prompt")
    parts = open_svg(h, "Decode speed by model", sub)
    vmax = max(max(r.short or 0, r.long or 0) for r in rows)
    ticks = nice_ticks(vmax)
    x1 = W - VALUE_ROOM
    sx = lambda v: PLOT_X0 + (x1 - PLOT_X0) * v / ticks[-1]  # noqa: E731
    lx = legend_swatch(parts, 24, 86, "url(#g)", False, "one GPU")
    legend_swatch(parts, lx, 86, "url(#g)", True, "two GPUs (hatched, labelled)")
    x_axis(parts, ticks, sx, top - 6, bottom, "decode tok/s")
    for i, r in enumerate(rows):
        y = top + i * row_h
        cy = y + row_h / 2
        parts.append(t(LABEL_COL, cy + 4, r.label, 12, TEXT, "end", cls="label"))
        bw = sx(r.short) - sx(0)
        parts.append(f'<rect x="{sx(0):.1f}" y="{cy - 7:.1f}" width="{bw:.1f}" height="14" fill="url(#g)"/>')
        if r.gpus > 1:
            parts.append(f'<rect x="{sx(0):.1f}" y="{cy - 7:.1f}" width="{bw:.1f}" height="14" fill="url(#hatch)"/>')
        if r.long is not None:
            parts.append(f'<line class="tick-long" x1="{sx(r.long):.1f}" y1="{cy - 10:.1f}" x2="{sx(r.long):.1f}" '
                         f'y2="{cy + 10:.1f}" stroke="{TEXT}" stroke-width="2"/>')
        vx = sx(max(r.short, r.long or 0)) + 8
        parts.append(t(vx, cy + 4, fmt(r.short), 12, TEXT, cls="value"))
        if r.gpus > 1:
            parts.append(t(vx + len(fmt(r.short)) * CHAR_W + 8, cy + 4, f"{r.gpus} GPUs", 11, MUTED, cls="gpus"))
    return close_svg(parts, h, source)


def concurrency(tb: Table, source: str) -> str | None:
    rows = sorted((r for r in tb.rows if r.conc is not None), key=lambda r: -(r.conc or 0))
    if not rows:
        return None
    n = re.sub(r"\D", "", tb.conc_col or "") or "N"
    row_h = 30
    top, bottom, h = bar_frame(len(rows), row_h)
    parts = open_svg(h, f"One request versus {n} at once",
                     f"Output tok/s: one stream, and the total across {n} simultaneous short requests")
    ticks = nice_ticks(max(max(r.conc or 0, r.short or 0) for r in rows))
    x1 = W - VALUE_ROOM
    sx = lambda v: PLOT_X0 + (x1 - PLOT_X0) * v / ticks[-1]  # noqa: E731
    lx = legend_swatch(parts, 24, 86, PALE, False, "1 request (upper bar)")
    legend_swatch(parts, lx, 86, "url(#g)", False, f"{n} at once, total (lower bar)")
    x_axis(parts, ticks, sx, top - 6, bottom, "output tok/s")
    for i, r in enumerate(rows):
        y = top + i * row_h
        parts.append(t(LABEL_COL, y + row_h / 2 + 4, r.label + (f"  ({r.gpus} GPUs)" if r.gpus > 1 else ""),
                       12, TEXT, "end", cls="label"))
        for j, (v, fill) in enumerate(((r.short, PALE), (r.conc, "url(#g)"))):
            by = y + 4 + j * 11
            parts.append(f'<rect x="{sx(0):.1f}" y="{by:.1f}" width="{sx(v) - sx(0):.1f}" height="10" fill="{fill}"/>')
            parts.append(t(sx(v) + 6, by + 9, fmt(v), 11, TEXT if j else MUTED, cls="value"))
    return close_svg(parts, h, source)


def efficiency(tb: Table, source: str) -> str | None:
    rows = [r for r in tb.rows if r.watts]
    if not rows:
        return None
    rows.sort(key=lambda r: -(r.short / r.watts))
    row_h = 24
    top, bottom, h = bar_frame(len(rows), row_h)
    parts = open_svg(h, "Decode tokens per watt",
                     "Short-prompt tok/s divided by median board power during decode (all GPUs the model uses)")
    ticks = nice_ticks(max(r.short / r.watts for r in rows))
    x1 = W - VALUE_ROOM - 20
    sx = lambda v: PLOT_X0 + (x1 - PLOT_X0) * v / ticks[-1]  # noqa: E731
    lx = legend_swatch(parts, 24, 86, "url(#g)", False, "one GPU")
    legend_swatch(parts, lx, 86, "url(#g)", True, "two GPUs (hatched, labelled)")
    x_axis(parts, ticks, sx, top - 6, bottom, "tok/s per watt")
    for i, r in enumerate(rows):
        v = r.short / r.watts
        cy = top + i * row_h + row_h / 2
        parts.append(t(LABEL_COL, cy + 4, r.label, 12, TEXT, "end", cls="label"))
        bw = sx(v) - sx(0)
        parts.append(f'<rect x="{sx(0):.1f}" y="{cy - 7:.1f}" width="{bw:.1f}" height="14" fill="url(#g)"/>')
        if r.gpus > 1:
            parts.append(f'<rect x="{sx(0):.1f}" y="{cy - 7:.1f}" width="{bw:.1f}" height="14" fill="url(#hatch)"/>')
        s = f"{v:.2f}"
        parts.append(t(sx(v) + 8, cy + 4, s, 12, TEXT, cls="value"))
        tail = f"{r.watts:.0f} W" + (f", {r.gpus} GPUs" if r.gpus > 1 else "")
        parts.append(t(sx(v) + 8 + len(s) * CHAR_W + 8, cy + 4, tail, 11, MUTED, cls="gpus" if r.gpus > 1 else "watts"))
    return close_svg(parts, h, source)


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def speed_vs_quality(tb: Table, source: str) -> str | None:
    rows = [r for r in tb.rows if r.tool]
    if not rows:
        return None
    denom = rows[0].tool[1]
    h = 720
    x0, x1, y0, y1 = 72, W - 36, 128, h - 84  # y0 top, y1 bottom
    parts = open_svg(h, "Speed against tool-calling quality",
                     "Short-prompt decode tok/s against tool-eval pass rate; rows without a score are left out")
    xt = nice_ticks(max(r.short for r in rows) * 1.08)
    sx = lambda v: x0 + (x1 - x0) * v / xt[-1]  # noqa: E731
    yt = [0, 20, 40, 60, 80, 100]
    sy = lambda p: y1 - (y1 - y0) * p / 100  # noqa: E731
    lx = 24
    parts.append(f'<circle cx="{lx + 6}" cy="82" r="5" fill="{GREEN_B}"/>')
    parts.append(t(lx + 16, 86, "one GPU", 12, MUTED))
    parts.append(f'<rect x="{lx + 96}" y="77" width="10" height="10" fill="none" stroke="{TEXT}" stroke-width="2"/>')
    parts.append(t(lx + 112, 86, "two GPUs", 12, MUTED))
    for p in yt:
        y = sy(p)
        cls = "axis-zero" if p == 0 else ""
        stroke = AXIS if p == 0 else GRID
        c = f' class="{cls}"' if cls else ""
        parts.append(f'<line{c} x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{stroke}"/>')
        parts.append(t(x0 - 8, y + 4, f"{p}%", 11, MUTED, "end", cls="tick-zero" if p == 0 else "tick"))
    x_axis(parts, xt, sx, y0, y1, "decode tok/s")
    parts.append(t(x0 - 40, y0 - 14, f"tool-eval pass rate (of {denom})" if all(r.tool[1] == denom for r in rows)
                   else "tool-eval pass rate", 11, MUTED, "start"))

    pts = [(sx(r.short), sy(100 * r.tool[0] / r.tool[1]), r) for r in rows]
    boxes: list[tuple[float, float, float, float]] = [(x - 6, y - 6, x + 6, y + 6) for x, y, _ in pts]
    labels: list[str] = []
    # Points with a close neighbour are labelled in a callout column (pass 2);
    # the rest get a label right beside the point where it overlaps nothing.
    def near(p: tuple[float, float, Row], q: tuple[float, float, Row]) -> bool:
        return q is not p and abs(q[0] - p[0]) < 60 and abs(q[1] - p[1]) < 24

    # clusters = connected groups of near points; groups of three or more go to callouts
    group: dict[int, int] = {}
    for i, p in enumerate(pts):
        if i in group:
            continue
        group[i], stack = i, [i]
        while stack:
            k = stack.pop()
            for j, q in enumerate(pts):
                if j not in group and near(pts[k], q):
                    group[j] = i
                    stack.append(j)
    sizes = {g: list(group.values()).count(g) for g in set(group.values())}
    callouts = [p for i, p in enumerate(pts) if sizes[group[i]] >= 3]
    for x, y, r in sorted((p for i, p in enumerate(pts) if sizes[group[i]] < 3), key=lambda p: (p[1], p[0])):
        tw = len(r.label) * 6.0 + 4
        placed = False
        for dx, dy, anchor in ((9, 4, "start"), (-9, 4, "end"), (0, -10, "middle"), (0, 19, "middle")):
            lx0 = x + dx if anchor == "start" else x + dx - tw if anchor == "end" else x - tw / 2
            box = (lx0, y + dy - 11, lx0 + tw, y + dy + 3)
            if box[0] < x0 + 2 or box[2] > W - 4 or box[1] < y0 or box[3] > y1 - 2:
                continue
            if any(_overlap(box, bb) for bb in boxes):
                continue
            boxes.append(box)
            labels.append(t(x + dx, y + dy, r.label, 11, TEXT, anchor, cls="label"))
            placed = True
            break
        if not placed:
            callouts.append((x, y, r))
    # Pass 2: crowded points get a label in a stacked column in the empty space
    # below and right of the cluster, joined by a leader line.
    if callouts:
        cx = max(x for x, _, _ in callouts) + 70
        line_h = 17
        col_w = max(len(r.label) for _, _, r in callouts) * 6.0 + 4
        # start below every point and label that shares the column's x range
        under = [bb[3] for bb in boxes if bb[2] > cx - 70 and bb[0] < cx + col_w]
        cy = max(under + [max(y for _, y, _ in callouts)]) + 36
        cy = min(cy, y1 - 12 - line_h * (len(callouts) - 1))
        # order by the angle each leader makes from the column's top, so leaders do not cross
        for i, (x, y, r) in enumerate(sorted(callouts, key=lambda p: -math.atan2(cy - p[1], cx - p[0]))):
            ly = cy + i * line_h
            labels.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{cx - 4:.1f}" y2="{ly - 4:.1f}" '
                          f'stroke="{AXIS}" stroke-width="1"/>')
            labels.append(t(cx, ly, r.label, 11, TEXT, "start", cls="label"))
    parts.extend(labels)
    for x, y, r in pts:
        if r.gpus > 1:
            parts.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{BG}" '
                         f'stroke="{TEXT}" stroke-width="2"><title>{escape(r.label)}</title></rect>')
        else:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{GREEN_B}" stroke="{BG}" stroke-width="1.5">'
                         f'<title>{escape(r.label)}</title></circle>')
    return close_svg(parts, h, source)


# ---------------------------------------------------------------- main

def render_all(csv_path: Path, out_dir: Path, source: str | None = None, verbose: bool = True) -> list[Path]:
    tb = load(csv_path)
    if not tb.rows:
        raise SystemExit(f"no rows with a decode figure in {csv_path}")
    src = source or f"Source: vllm-bench, {csv_path.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, fn in (("decode-ranking.svg", decode_ranking), ("speed-vs-quality.svg", speed_vs_quality),
                     ("concurrency.svg", concurrency), ("efficiency.svg", efficiency)):
        svg = fn(tb, src)
        if svg is None:
            if verbose:
                print(f"skipped {name}: the CSV has no data for it")
            continue
        p = out_dir / name
        p.write_text(svg, encoding="utf-8")
        written.append(p)
        if verbose:
            print(f"wrote {p}")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Static SVG charts from a vllm-bench results.csv")
    ap.add_argument("csv", help="results.csv written by bench.py (extra quality columns optional)")
    ap.add_argument("--out", default="charts", help="output directory (default charts)")
    ap.add_argument("--source", help="source line printed under every chart")
    args = ap.parse_args(argv)
    render_all(Path(args.csv), Path(args.out), args.source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
