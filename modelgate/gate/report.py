"""Self-contained HTML release report: inline CSS, inline SVG, a few lines of inline JS.

``render_html(decision)`` is a pure function of the GateDecision - it reads no files and no
clock - which is what lets ``gate verify`` re-render a report and compare it byte-for-byte.
No network: no fonts, scripts or images are fetched. Colours follow the dataviz reference
palette (text tokens for text, one accent hue for the released candidate, status colours
only for verdicts and always with an icon and a label).
"""

from __future__ import annotations

import json
import math
from html import escape

from ..artifacts import GateDecision, ParetoPoint, ParetoSummary, RunDecision, RunSummary
from ..common.io import dumps
from .signing import embed

STATUS_LABEL = {"pass": "Pass", "fail": "Fail", "inconclusive": "Inconclusive"}
EXIT_MEANING = {
    0: "every candidate passed every rule",
    1: "at least one candidate failed a rule",
    2: "no failures, but at least one verdict is inconclusive",
}


def e(value: object) -> str:
    return escape(str(value), quote=True)


def fmt_num(v: float | None, digits: int = 3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def fmt_ci(v: float | None, ci: list[float] | None, digits: int = 3) -> str:
    if v is None:
        return "–"
    if not ci:
        return f"{v:.{digits}f}"
    return f"{v:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def fmt_usd(v: float | None) -> str:
    if v is None:
        return "–"
    return f"${v:,.2f}" if v >= 1 else f"${v:.3f}"


def fmt_ms(v: float | None) -> str:
    return "–" if v is None else f"{v:,.0f} ms"


def fmt_axis(metric: str, v: float) -> str:
    if metric.endswith("_usd"):
        return fmt_usd(v)
    if metric.endswith("_ms"):
        return f"{v:,.0f}"
    return f"{v:g}"


# ----------------------------------------------------------------------------- icons

_GLYPH = {
    "pass": '<path d="M4.6 8.4l2.1 2.1 4.7-4.9" class="glyph"/>',
    "fail": '<path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" class="glyph"/>',
    "inconclusive": '<path d="M5 8h6" class="glyph dark"/>',
    "warn": '<path d="M8 4.6v4.2M8 11.2v.2" class="glyph dark"/>',
    "info": '<path d="M8 7.4v4M8 4.8v.2" class="glyph"/>',
}


def icon(kind: str) -> str:
    return (
        f'<svg class="ico {kind}" viewBox="0 0 16 16" width="16" height="16" '
        f'aria-hidden="true"><circle cx="8" cy="8" r="7.2"/>{_GLYPH[kind]}</svg>'
    )


def badge(status: str) -> str:
    return f'<span class="badge">{icon(status)}{STATUS_LABEL[status]}</span>'


# ----------------------------------------------------------------------------- chart


def _nice_step(span: float, target: int = 5) -> float:
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _linear_ticks(lo: float, hi: float) -> list[float]:
    step = _nice_step(hi - lo)
    start = math.ceil(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _log_ticks(lo: float, hi: float) -> list[float]:
    """Ticks between 10**lo and 10**hi at 1-2-5 per decade (1-only when that is too many)."""
    out = []
    for mults in ((1, 2, 5), (1, 3), (1,)):
        out = [
            m * 10**k
            for k in range(math.floor(lo) - 1, math.ceil(hi) + 1)
            for m in mults
            if lo <= math.log10(m * 10**k) <= hi
        ]
        if len(out) <= 7:
            break
    return out


def pareto_svg(p: ParetoSummary) -> str:
    pts = [pt for pt in p.points if pt.x is not None and pt.y is not None]
    if not pts:
        return '<p class="muted">No runs report both a cost and a quality value to plot.</p>'
    W, H, ML, MR, MT, MB = 760, 420, 72, 176, 24, 58
    log = p.x_scale == "log"

    def tx(v: float) -> float:
        return math.log10(v) if log else v

    xs = [tx(pt.x) for pt in pts]
    x0, x1 = min(xs), max(xs)
    xpad = (x1 - x0) * 0.08 if x1 > x0 else (0.3 if log else max(abs(x0) * 0.2, 1e-3))
    x0, x1 = x0 - xpad, x1 + xpad
    ys = [pt.y for pt in pts]
    ys += [c for pt in pts if pt.y_ci95 for c in pt.y_ci95]
    ys += [r.value for r in p.references if r.axis == "y"]
    y0, y1 = min(ys), max(ys)
    ypad = (y1 - y0) * 0.08 if y1 > y0 else 0.05
    y0, y1 = y0 - ypad, y1 + ypad
    if min(ys) >= 0 and max(ys) <= 1:
        y0, y1 = max(0.0, y0), min(1.0, y1)

    def sx(v: float) -> float:
        return ML + (tx(v) - x0) / (x1 - x0) * (W - ML - MR)

    def sy(v: float) -> float:
        return MT + (y1 - v) / (y1 - y0) * (H - MT - MB)

    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="group" '
        f'aria-label="{e(p.y_metric)} versus {e(p.x_metric)} for each run">'
    ]
    for t in _linear_ticks(y0, y1):
        y = sy(t)
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(
            f'<text class="tick" x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end">{t:g}</text>'
        )
    xt = _log_ticks(x0, x1) if log else _linear_ticks(x0, x1)
    for t in xt:
        x = sx(t)
        out.append(
            f'<line class="tickmark" x1="{x:.1f}" x2="{x:.1f}" y1="{H - MB}" y2="{H - MB + 5}"/>'
        )
        out.append(
            f'<text class="tick" x="{x:.1f}" y="{H - MB + 19}" text-anchor="middle">'
            f"{e(fmt_axis(p.x_metric, t))}</text>"
        )
    out.append(f'<line class="axis" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/>')
    out.append(f'<line class="axis" x1="{ML}" x2="{ML}" y1="{MT}" y2="{H - MB}"/>')
    x_title = f"{p.x_metric}" + (" (log scale)" if log else "")
    out.append(
        f'<text class="axis-title" x="{(ML + W - MR) / 2:.1f}" y="{H - 14}" '
        f'text-anchor="middle">{e(x_title)} — lower is better</text>'
    )
    y_title = f"{p.y_metric}" + (f" on {p.task}" if p.task else "") + " (95% CI)"
    out.append(
        f'<text class="axis-title" transform="translate(18 {(MT + H - MB) / 2:.1f}) '
        f'rotate(-90)" text-anchor="middle">{e(y_title)}</text>'
    )

    for ref in p.references:  # threshold lines: dashed, named and numbered at the end
        if ref.axis == "y":
            y = sy(ref.value)
            out.append(f'<line class="ref" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(
                f'<text class="ref-label" x="{W - MR + 6}" y="{y + 4:.1f}">{e(ref.label)}</text>'
            )
        else:
            x = sx(ref.value)
            out.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{MT}" y2="{H - MB}"/>')
            out.append(
                f'<text class="ref-label" x="{x + 4:.1f}" y="{MT + 10}">{e(ref.label)}</text>'
            )

    front = sorted((pt for pt in pts if pt.frontier), key=lambda pt: pt.x)
    if len(front) > 1:
        coords = " ".join(f"{sx(pt.x):.1f},{sy(pt.y):.1f}" for pt in front)
        out.append(f'<polyline class="frontier" points="{coords}"/>')

    for pt in pts:
        if pt.y_ci95:
            x, ya, yb = sx(pt.x), sy(pt.y_ci95[0]), sy(pt.y_ci95[1])
            out.append(
                f'<path class="ci" d="M{x:.1f} {ya:.1f}V{yb:.1f}'
                f'M{x - 4:.1f} {ya:.1f}h8M{x - 4:.1f} {yb:.1f}h8"/>'
            )

    # Labels: try right of the mark, then above-right, below-right, left; keep the first
    # spot that collides with no placed label, no other mark and stays inside the canvas.
    # A label moved off its mark gets a hairline leader.
    boxes: list[tuple[float, float, float, float]] = []
    for ref in p.references:  # labels must not sit on a threshold line
        if ref.axis == "y":
            boxes.append((ML, sy(ref.value) - 3, W - MR, sy(ref.value) + 3))
        else:
            boxes.append((sx(ref.value) - 3, MT, sx(ref.value) + 3, H - MB))
    marks = [(sx(q.x), sy(q.y)) for q in pts]
    for pt in sorted(pts, key=lambda q: (sy(q.y), q.run_id)):
        x, y = sx(pt.x), sy(pt.y)
        tags = ["reference"] if pt.is_baseline else [STATUS_LABEL.get(pt.status, pt.status)]
        tags += [
            t
            for t, on in (
                ("released", pt.released),
                ("knee", pt.knee and not pt.released),
                ("dominated", pt.dominated),
            )
            if on
        ]
        sub = " · ".join(tags)
        width = max(7.0 * len(pt.run_id), 6.0 * len(sub)) + 4
        spots = [
            (14, 0, "start"),
            (12, -26, "start"),
            (12, 26, "start"),
            (-14, 0, "end"),
            (-12, -26, "end"),
            (-12, 26, "end"),
            (12, -42, "start"),
            (12, 42, "start"),
            (-12, -42, "end"),
            (-12, 42, "end"),
        ]
        chosen = spots[0]
        for dx, dy, anchor in spots:
            left = x + dx if anchor == "start" else x + dx - width
            box = (left, y + dy - 13, left + width, y + dy + 17)
            inside = box[0] >= ML - 4 and box[2] <= W - 2 and box[1] >= 0 and box[3] <= H - MB
            clash = any(
                box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes
            )
            hits_mark = any(
                box[0] - 7 < mx < box[2] + 3 and box[1] - 4 < my < box[3] + 4
                for mx, my in marks
                if (mx, my) != (x, y)
            )
            if inside and not clash and not hits_mark:
                chosen = (dx, dy, anchor)
                break
        dx, dy, anchor = chosen
        left = x + dx if anchor == "start" else x + dx - width
        boxes.append((left, y + dy - 13, left + width, y + dy + 17))
        if dy:
            ex = x + dx - (3 if anchor == "start" else -3)
            out.append(
                f'<line class="leader" x1="{x:.1f}" y1="{y + (6 if dy > 0 else -6):.1f}" '
                f'x2="{ex:.1f}" y2="{y + dy - 4:.1f}"/>'
            )
        out.append(
            f'<text class="pt-label" x="{x + dx:.1f}" y="{y + dy - 1:.1f}" '
            f'text-anchor="{anchor}">{e(pt.run_id)}</text>'
            f'<text class="pt-sub" x="{x + dx:.1f}" y="{y + dy + 13:.1f}" '
            f'text-anchor="{anchor}">{e(sub)}</text>'
        )

    for pt in pts:
        x, y = sx(pt.x), sy(pt.y)
        if pt.is_baseline:
            mark = (
                f'<rect class="mk baseline" x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" '
                f'height="11" transform="rotate(45 {x:.1f} {y:.1f})"/>'
            )
        elif pt.dominated:
            mark = f'<circle class="mk dominated" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'
        else:
            kind = "released" if pt.released else "other"
            mark = f'<circle class="mk {kind}" cx="{x:.1f}" cy="{y:.1f}" r="6"/>'
        if pt.released:
            mark = f'<circle class="halo" cx="{x:.1f}" cy="{y:.1f}" r="11"/>' + mark
        elif pt.knee:
            mark = f'<circle class="halo knee" cx="{x:.1f}" cy="{y:.1f}" r="11"/>' + mark
        tip = [
            f"{p.y_metric} {fmt_ci(pt.y, pt.y_ci95)}",
            pt.run_id + (" (baseline)" if pt.is_baseline else ""),
            f"{p.x_metric} {fmt_axis(p.x_metric, pt.x)}",
            " · ".join(
                t
                for t in (
                    "" if pt.is_baseline else STATUS_LABEL.get(pt.status, pt.status),
                    "released" if pt.released else "",
                    "knee" if pt.knee else "",
                    "on frontier" if pt.frontier else "dominated" if pt.dominated else "",
                )
                if t
            ),
        ]
        out.append(
            f'<g class="pt" tabindex="0" role="img" aria-label="{e(", ".join(tip))}" '
            f'data-tip=\'{e(json.dumps(tip))}\'><circle class="hit" cx="{x:.1f}" '
            f'cy="{y:.1f}" r="13"/>{mark}</g>'
        )
    out.append("</svg>")
    return "".join(out)


def legend() -> str:
    items = [
        ('<circle class="mk released" cx="9" cy="8" r="5"/>', "released candidate"),
        ('<circle class="mk other" cx="9" cy="8" r="5"/>', "other candidate"),
        ('<circle class="mk dominated" cx="9" cy="8" r="4.5"/>', "dominated (hollow)"),
        (
            '<rect class="mk baseline" x="4.5" y="3.5" width="9" height="9" '
            'transform="rotate(45 9 8)"/>',
            "baseline",
        ),
        ('<line class="frontier" x1="1" x2="17" y1="8" y2="8"/>', "Pareto frontier"),
        ('<line class="ref" x1="1" x2="17" y1="8" y2="8"/>', "policy threshold"),
        ('<circle class="halo knee" cx="9" cy="8" r="6"/>', "knee point"),
    ]
    return (
        '<ul class="legend">'
        + "".join(
            f'<li><svg viewBox="0 0 18 16" width="18" height="16" aria-hidden="true">{svg}</svg>'
            f"{e(label)}</li>"
            for svg, label in items
        )
        + "</ul>"
    )


def pareto_table(p: ParetoSummary) -> str:
    rows = "".join(
        f"<tr><td>{e(pt.run_id)}{' (baseline)' if pt.is_baseline else ''}</td>"
        f'<td class="num">{e(fmt_axis(p.x_metric, pt.x) if pt.x is not None else "–")}</td>'
        f'<td class="num">{e(fmt_ci(pt.y, pt.y_ci95))}</td>'
        f"<td>{'yes' if pt.frontier else 'no'}</td><td>{'yes' if pt.dominated else 'no'}</td>"
        f"<td>{'yes' if pt.knee else ''}</td><td>{'yes' if pt.released else ''}</td></tr>"
        for pt in p.points
    )
    return (
        f'<table><thead><tr><th>run</th><th class="num">{e(p.x_metric)}</th>'
        f'<th class="num">{e(p.y_metric)} [95% CI]</th><th>frontier</th><th>dominated</th>'
        f"<th>knee</th><th>released</th></tr></thead><tbody>{rows}</tbody></table>"
    )


# ----------------------------------------------------------------------------- page


def _primary(run: RunSummary, metric: str | None, task: str | None):
    for res in run.results:
        if (task is None or res.task_id == task) and metric in res.metrics:
            return res.metrics[metric]
    return None


def _overview(d: GateDecision) -> str:
    metric = d.pareto.y_metric if d.pareto else None
    task = d.pareto.task if d.pareto else None
    pmap: dict[str, ParetoPoint] = {pt.run_id: pt for pt in d.pareto.points} if d.pareto else {}
    rows = []
    for run in d.runs:
        mv = _primary(run, metric, task)
        counts = {s: sum(v.status == s for v in run.verdicts) for s in STATUS_LABEL}
        pt = pmap.get(run.run_id)
        notes = [
            n
            for n, on in (
                ("released", d.released == run.run_id),
                ("knee", bool(pt and pt.knee)),
                ("dominated", bool(pt and pt.dominated)),
            )
            if on
        ]
        rows.append(
            f'<tr><td><strong>{e(run.run_id)}</strong><div class="muted small">'
            f"{e(run.base_model or '')}</div></td><td>{badge(run.status)}</td>"
            f'<td class="num">{e(fmt_ci(mv.value, mv.ci95) if mv else "–")}</td>'
            f'<td class="num">{e(fmt_usd(run.total_usd))}</td>'
            f'<td class="num">{e(fmt_ms(run.p95_latency_ms))}</td>'
            f'<td class="num">{counts["pass"]} / {counts["fail"]} / {counts["inconclusive"]}</td>'
            f"<td>{e(', '.join(notes))}</td></tr>"
        )
    if d.baseline is not None:
        b = d.baseline
        mv = _primary(b, metric, task)
        rows.append(
            f'<tr class="ref-row"><td>{e(b.run_id)}<div class="muted small">'
            f'{e(b.base_model or "")}</div></td><td class="muted">baseline (reference)</td>'
            f'<td class="num">{e(fmt_ci(mv.value, mv.ci95) if mv else "–")}</td>'
            f'<td class="num">{e(fmt_usd(b.total_usd))}</td>'
            f'<td class="num">{e(fmt_ms(b.p95_latency_ms))}</td><td></td><td></td></tr>'
        )
    head = (
        f'<tr><th>run</th><th>verdict</th><th class="num">{e(metric or "quality")}'
        f'{" on " + e(task) if task else ""} [95% CI]</th><th class="num">total cost</th>'
        '<th class="num">p95 latency</th><th class="num">rules pass / fail / inc.</th>'
        "<th>notes</th></tr>"
    )
    return (
        f'<div class="table-wrap"><table><thead>{head}</thead><tbody>{"".join(rows)}'
        "</tbody></table></div>"
    )


def _observed(v) -> str:
    if v.observed is None:
        return "–"
    if v.task is None:  # system metric: a measurement, not an estimate
        return e(f"{v.observed:g}")
    text = e(fmt_ci(v.observed, v.ci95))
    if v.delta is not None:
        ci = f" [{v.delta_ci95[0]:+.3f}, {v.delta_ci95[1]:+.3f}]" if v.delta_ci95 else ""
        text += f'<div class="muted small">Δ {v.delta:+.3f}{e(ci)}</div>'
    return text


def _verdicts(run: RunDecision) -> str:
    rows = []
    for v in run.verdicts:
        method = f' <span class="muted">({e(v.ci_method)})</span>' if v.ci_method else ""
        rows.append(
            f'<tr class="v-main"><td><strong>{e(v.rule_id)}</strong> {e(v.metric)}'
            f'<div class="muted small">{e("task " + v.task if v.task else "run-level")}</div></td>'
            f'<td class="num">{_observed(v)}</td><td>{e(v.threshold)}</td>'
            f"<td>{badge(v.status)}</td></tr>"
            f'<tr class="v-reason"><td colspan="4">{e(v.reason)}{method}</td></tr>'
        )
    return (
        '<div class="table-wrap"><table><thead><tr><th>rule</th>'
        '<th class="num">observed [95% CI]</th><th>threshold</th><th>verdict</th></tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;
--text-secondary:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,0.10);
--accent:#257de0;--muted-mark:#666666;--good:#0aac23;--warning:#fbb315;--serious:#f18a59;
--critical:#dc3c3d;--ink-on-fill:#ffffff;--ink-on-warning:#0b0b0b}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,0.10);
--accent:#338ced;--muted-mark:#9c9c9c}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,0.10);--accent:#338ced;--muted-mark:#9c9c9c}
*{box-sizing:border-box}
body.viz-root{margin:0;background:var(--page);color:var(--text-primary);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 24px 64px}
header.top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.eyebrow{font-size:13px;color:var(--text-secondary);letter-spacing:.02em}
h1{font-size:30px;line-height:1.2;margin:4px 0 6px;font-weight:650}
h2{font-size:18px;margin:0 0 4px;font-weight:620}
h3{font-size:15px;margin:20px 0 8px;font-weight:620;display:flex;gap:10px;align-items:center}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
padding:20px 22px;margin-top:18px}
.lede{color:var(--text-secondary);margin:0 0 14px}
.muted{color:var(--text-secondary)}.small{font-size:12px}
code{font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace}
.hero{display:flex;align-items:center;gap:14px}
.hero .ico{width:34px;height:34px}
.hero-text{font-size:36px;font-weight:650;line-height:1.15}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;
margin-top:16px}
.tile{border:1px solid var(--border);border-radius:10px;padding:10px 14px}
.tile .label{font-size:12px;color:var(--text-secondary)}
.tile .value{font-size:24px;font-weight:620}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-weight:600;color:var(--text-secondary);font-size:12px;
border-bottom:1px solid var(--axis);padding:6px 8px;vertical-align:bottom}
td{border-bottom:1px solid var(--grid);padding:8px;vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.ref-row td{color:var(--text-secondary)}
.table-wrap{overflow-x:auto}
tr.v-main td{border-bottom:none;padding-bottom:2px}
tr.v-reason td{padding-top:0;padding-bottom:10px;color:var(--text-secondary);font-size:12.5px}
.badge{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-weight:560}
.ico circle{stroke:none}
.ico.pass circle{fill:var(--good)}.ico.fail circle{fill:var(--critical)}
.ico.inconclusive circle,.ico.warn circle{fill:var(--warning)}
.ico.info circle{fill:var(--text-secondary)}
.ico .glyph{fill:none;stroke:var(--ink-on-fill);stroke-width:1.8;stroke-linecap:round;
stroke-linejoin:round}
.ico .glyph.dark{stroke:var(--ink-on-warning)}
figure{margin:0}
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .axis,.chart .tickmark{stroke:var(--axis);stroke-width:1}
.chart .tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.chart .axis-title{fill:var(--text-secondary);font-size:12px}
.chart .ref,.legend .ref{stroke:var(--text-secondary);stroke-width:1.5;stroke-dasharray:6 4}
.chart .ref-label{fill:var(--text-secondary);font-size:11px}
.frontier{fill:none;stroke:var(--axis);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.chart .ci{stroke:var(--text-secondary);stroke-width:1.5;opacity:.55}
.chart .leader{stroke:var(--axis);stroke-width:1}
.mk.released{fill:var(--accent);stroke:var(--surface-1);stroke-width:2}
.mk.other{fill:var(--muted-mark);stroke:var(--surface-1);stroke-width:2}
.mk.dominated{fill:var(--surface-1);stroke:var(--muted-mark);stroke-width:2}
.mk.baseline{fill:var(--surface-1);stroke:var(--text-secondary);stroke-width:2}
.halo{fill:none;stroke:var(--accent);stroke-width:1.5}
.halo.knee{stroke:var(--text-secondary);stroke-dasharray:3 3}
.chart .pt-label{fill:var(--text-primary);font-size:12px;font-weight:600}
.chart .pt-sub{fill:var(--text-secondary);font-size:11px}
.chart .hit{fill:transparent}
.chart .pt{cursor:default;outline:none}
.chart .pt:hover .mk,.chart .pt:focus .mk{filter:brightness(1.15)}
.chart .pt:focus-visible .hit{stroke:var(--accent);stroke-width:1.5}
.legend{list-style:none;padding:0;margin:12px 0 0;display:flex;flex-wrap:wrap;gap:6px 18px;
font-size:12px;color:var(--text-secondary)}
.legend li{display:flex;align-items:center;gap:6px}
figcaption{font-size:13px;color:var(--text-secondary);margin-top:10px}
details{margin-top:12px}summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
ul.caveats{list-style:none;padding:0;margin:0}
ul.caveats li{display:flex;gap:10px;padding:8px 0;border-bottom:1px solid var(--grid)}
ul.caveats .src{font-size:12px;color:var(--text-secondary);min-width:120px}
#tooltip{position:absolute;z-index:10;background:var(--surface-1);border:1px solid var(--border);
border-radius:8px;padding:8px 10px;box-shadow:0 4px 16px rgba(0,0,0,.12);pointer-events:none;
font-size:12px;max-width:280px}
#tooltip .tip-value{font-weight:650;font-size:13px;color:var(--text-primary)}
#tooltip .tip-label{color:var(--text-secondary)}
button.theme{background:none;border:1px solid var(--border);color:var(--text-secondary);
border-radius:8px;padding:6px 10px;font:inherit;font-size:12px;cursor:pointer}
.sig{word-break:break-all}
"""

JS = """
(function(){
  var root=document.documentElement,btn=document.getElementById('theme-toggle');
  if(btn){btn.addEventListener('click',function(){
    var cur=root.getAttribute('data-theme')||(window.matchMedia&&
      window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
    root.setAttribute('data-theme',cur==='dark'?'light':'dark');});}
  var tip=document.getElementById('tooltip');
  function show(el){
    var lines=JSON.parse(el.getAttribute('data-tip'));
    while(tip.firstChild){tip.removeChild(tip.firstChild);}
    lines.forEach(function(line,i){var d=document.createElement('div');
      d.className=i===0?'tip-value':'tip-label';d.textContent=line;tip.appendChild(d);});
    tip.hidden=false;var r=el.getBoundingClientRect();
    tip.style.left=(window.scrollX+r.right+8)+'px';tip.style.top=(window.scrollY+r.top-6)+'px';}
  function hide(){tip.hidden=true;}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointerenter',function(){show(el);});
    el.addEventListener('pointerleave',hide);
    el.addEventListener('focus',function(){show(el);});
    el.addEventListener('blur',hide);});
})();
"""


def render_html(d: GateDecision) -> str:
    n = len(d.runs)
    counts = {s: sum(r.status == s for r in d.runs) for s in STATUS_LABEL}
    if d.released:
        hero_icon, hero = icon("pass"), f"Release {e(d.released)}"
        sub = (
            f"{e(d.released)} passed every rule and was selected by "
            f"<code>select: {e(d.selection)}</code> among {counts['pass']} passing "
            f"candidate{'s' if counts['pass'] != 1 else ''}."
        )
    else:
        hero_icon = icon("fail" if counts["fail"] else "inconclusive")
        hero = "No release"
        sub = "No candidate passed every rule, so the policy releases nothing."
    tiles = "".join(
        f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div></div>'
        for label, value in (
            ("Candidates gated", n),
            ("Passed", counts["pass"]),
            ("Failed", counts["fail"]),
            ("Inconclusive", counts["inconclusive"]),
            ("Gate exit code", d.exit_code),
        )
    )
    pareto = ""
    if d.pareto:
        p = d.pareto
        knee_note = f" The knee of the frontier is <strong>{e(p.knee)}</strong>." if p.knee else ""
        frontier = " → ".join(e(r) for r in p.frontier) or "–"
        pareto = (
            f'<section class="card"><h2>Cost vs quality</h2><p class="lede">'
            f"{e(p.y_metric)}{' on ' + e(p.task) if p.task else ''} against {e(p.x_metric)} "
            f"for every gated run and the baseline. Frontier: {frontier}.{knee_note}</p>"
            f"<figure>{pareto_svg(p)}{legend()}<figcaption>Vertical bars are bootstrap 95% CIs. "
            "A point is dominated when another run is no more expensive and no worse, and "
            "strictly better on one axis. Hover or focus a point for its values."
            f"</figcaption></figure><details><summary>Table view</summary>{pareto_table(p)}"
            "</details></section>"
        )
    runs_html = "".join(
        f"<h3>{e(r.run_id)} {badge(r.status)}</h3>"
        f'<p class="muted small">evidence: {e(r.evidence or "none")} · run: '
        f"<code>{e(r.run_ref)}</code></p>{_verdicts(r)}"
        for r in d.runs
    )
    caveats = (
        "".join(
            f"<li>{icon('warn' if c.severity == 'warn' else 'info')}"
            f'<span class="src">{e(c.source)}</span><span>{e(c.message)}</span></li>'
            for c in d.caveats
        )
        or '<li><span class="muted">No caveats.</span></li>'
    )
    rules = d.policy.get("rules_described", [])
    policy_html = "".join(f"<li><code>{e(r)}</code></li>" for r in rules)
    inputs = "".join(
        f"<tr><td>{e(i.role)}</td><td><code>{e(i.path)}</code></td>"
        f'<td><code title="{e(i.sha256)}">{e(i.sha256[:16])}…</code></td></tr>'
        for i in d.inputs
    )
    sig = d.signature
    sig_html = (
        f"<p><strong>{e(sig.alg)}</strong>"
        + (
            f" · key id <code>{e(sig.key_id)}</code>"
            if sig.key_id
            else " · integrity digest only (set <code>MODELGATE_SIGNING_KEY</code> to sign)"
        )
        + f'</p><p class="sig"><code>{e(sig.value)}</code></p>'
        if sig
        else "<p>unsigned</p>"
    )
    decision_json = embed(dumps(d).strip())
    title = f"ModelGate release report: {d.released or 'no release'}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<style>{CSS}</style>
</head>
<body class="viz-root">
<main>
<header class="top"><div><div class="eyebrow">ModelGate release report</div>
<h1 class="hero">{hero_icon}<span class="hero-text">{hero}</span></h1>
<p class="lede">{sub}</p></div>
<button class="theme" id="theme-toggle" type="button">Toggle light/dark</button></header>
<section class="card"><p class="lede">Policy <code>{e(d.policy_ref)}</code> · baseline
<code>{e(d.baseline.run_id if d.baseline else "none")}</code> · generated {e(d.created_at)}.
Exit code {d.exit_code}: {e(EXIT_MEANING.get(d.exit_code, ""))}.</p>
<div class="tiles">{tiles}</div></section>
<section class="card"><h2>Candidates</h2><p class="lede">One row per gated run. Quality
values are bootstrap 95% CIs; verdict is the worst rule outcome.</p>{_overview(d)}</section>
{pareto}
<section class="card"><h2>Rule verdicts</h2><p class="lede">A rule passes only when its
whole 95% CI clears the threshold; a CI that straddles it is inconclusive, never a silent
pass.</p>{runs_html}</section>
<section class="card"><h2>Caveats carried forward</h2><p class="lede">From the eval suite
(Probe lint, judge calibration, contamination), metric sensitivity (Lens) and the gate
itself.</p><ul class="caveats">{caveats}</ul></section>
<section class="card"><h2>Policy</h2><ul>{policy_html}</ul>
<p class="muted small">pareto: {e(d.policy.get("pareto", ""))} · select: {e(d.selection)}</p>
</section>
<section class="card"><h2>Provenance and signature</h2>
<table><thead><tr><th>role</th><th>path</th><th>sha256</th></tr></thead>
<tbody>{inputs}</tbody></table>{sig_html}
<p class="muted small">Verify: <code>modelgate gate verify release.html</code> re-checks the
signature and that this page re-renders byte-for-byte from the embedded decision.</p></section>
<div id="tooltip" role="tooltip" hidden></div>
</main>
<script type="application/json" id="modelgate-decision">{decision_json}</script>
<script>{JS}</script>
</body>
</html>
"""
