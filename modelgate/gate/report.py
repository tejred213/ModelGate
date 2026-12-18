"""Self-contained HTML release report: inline CSS, inline SVG, a few lines of inline JS.

``render_html(decision)`` is a pure function of the GateDecision - it reads no files and no
clock - which is what lets ``gate verify`` re-render a report and compare it byte-for-byte.
No network: no fonts, scripts or images are fetched.

The page is written for two readers: whoever ran the gate, and whoever acts on its decision.
It opens with the decision as a sentence, then one row per candidate: every check as an icon
and a number, with the checks that held it back explained in words. Exact statistics, the
policy and the audit record (input hashes, signature) stay on the page, collapsed. Colours
follow the dataviz reference palette: text tokens for text, one accent hue for the released
model, status colours only for verdicts and always with an icon and a word.

Bump ``REPORT_FORMAT`` whenever the rendered page changes. It is stamped into the page, so
``gate verify`` can tell a report written by an older ModelGate from an edited one.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape

from ..artifacts import GateDecision, ParetoPoint, ParetoSummary, RunDecision, RunSummary, Verdict
from ..common.io import dumps
from .signing import embed

REPORT_FORMAT = 2
FORMAT_META_NAME = "modelgate-report-format"

STATUS_LABEL = {"pass": "Passed", "fail": "Failed", "inconclusive": "Inconclusive"}
EXIT_MEANING = {
    0: "every candidate passed every check",
    1: "at least one candidate failed a check",
    2: "no candidate failed, but at least one check was inconclusive",
}
_ORDER = {"pass": 1, "inconclusive": 2, "fail": 3}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MINUS = "−"

_NAMES = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "Macro F1",
    "f1_micro": "Micro F1",
    "pr_auc": "PR-AUC",
    "ece": "Calibration error",
    "brier": "Brier score",
    "mae": "Mean absolute error",
    "qwk": "Weighted kappa",
    "subset_accuracy": "Exact label-set match",
    "exact_match": "Exact match",
    "judge_pass_rate": "Judge pass rate",
    "p95_latency_ms": "p95 latency",
    "mean_latency_ms": "Mean latency",
    "train_usd": "Training cost",
    "eval_usd": "Evaluation cost",
    "total_usd": "Total cost",
}
_PROPER = {"Brier score"}  # names that keep their capital mid-sentence
_PERCENT = {"accuracy", "balanced_accuracy", "subset_accuracy", "exact_match", "judge_pass_rate"}
_SOURCES = {
    "probe lint": "Probe",
    "probe judge": "Probe",
    "probe contamination": "Probe",
    "lens": "Lens",
    "gate": "Gate",
}


def e(value: object) -> str:
    return escape(str(value), quote=True)


# ----------------------------------------------------------------------------- words & numbers


def metric_name(metric: str, start: bool = True) -> str:
    """'Calibration error' (or 'calibration error' mid-sentence); unknown names are tidied."""
    name = _NAMES.get(metric, metric.replace("_", " ").capitalize())
    if start or name in _PROPER or (len(name) > 1 and name[1].isupper()):
        return name
    return name[0].lower() + name[1:]


def _unit(metric: str) -> str:
    if metric in _PERCENT:
        return "pct"
    if metric.endswith("_ms"):
        return "ms"
    if metric.endswith("_usd"):
        return "usd"
    return "num"


def _is_zero(text: str) -> bool:
    return not any(ch in "123456789" for ch in text)


def fmt_usd(v: float | None) -> str:
    if v is None:
        return "–"
    if v == 0:
        return "$0"
    return f"${v:,.2f}" if abs(v) >= 1 else f"${v:.3f}"


def fmt_value(metric: str, v: float | None) -> str:
    """A measurement as a reader expects it: '88.5%', '0.128', '28 ms', '$1.20'."""
    if v is None:
        return "–"
    unit = _unit(metric)
    if unit == "pct":
        return f"{v * 100:.1f}%"
    if unit == "ms":
        return f"{v:,.0f} ms"
    if unit == "usd":
        return fmt_usd(v)
    return f"{v:.3f}"


def fmt_amount(metric: str, v: float, words: bool = False) -> str:
    """The size of a difference, unsigned: '0.8 pts' (or '0.8 points'), '12 ms', '0.030'."""
    v, unit = abs(v), _unit(metric)
    if unit == "pct":
        return f"{v * 100:.1f} {'points' if words else 'pts'}"
    if unit == "ms":
        return f"{v:,.0f} ms"
    if unit == "usd":
        return fmt_usd(v)
    return f"{v:.3f}"


def fmt_delta(metric: str, v: float | None) -> str:
    """A signed difference for a table cell: '−0.8 pts', '+12 ms'; no sign when it rounds to 0."""
    if v is None:
        return "–"
    text = fmt_amount(metric, v)
    return text if _is_zero(text) else (MINUS if v < 0 else "+") + text


def _limit_amount(metric: str, v: float) -> str:
    """A policy limit on a difference, as the policy states it: '1 point', '0.02', '5 ms'."""
    v, unit = abs(v), _unit(metric)
    if unit == "pct":
        n = f"{v * 100:g}"
        return f"{n} point{'' if n == '1' else 's'}"
    if unit == "ms":
        return f"{v:g} ms"
    if unit == "usd":
        return fmt_usd(v)
    return f"{v:g}"


def _limit_level(metric: str, v: float) -> str:
    """A policy limit on a value: '85%', '150 ms', '0.08'."""
    unit = _unit(metric)
    if unit == "pct":
        return f"{v * 100:g}%"
    if unit == "ms":
        return f"{v:g} ms"
    if unit == "usd":
        return fmt_usd(v)
    return f"{v:g}"


def _axis_title(metric: str) -> str:
    unit = {"ms": " (ms)", "usd": " (US$)"}.get(_unit(metric), "")
    return metric_name(metric) + unit


def fmt_axis(metric: str, v: float) -> str:
    if metric.endswith("_usd"):
        return fmt_usd(v)
    if metric.endswith("_ms"):
        return f"{v:,.0f}"
    return f"{v:g}"


def _when(stamp: str) -> str:
    try:
        t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return stamp
    t = t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)
    return f"{t.day} {_MONTHS[t.month - 1]} {t.year}, {t:%H:%M} UTC"


def _names(ids: list[str]) -> str:
    return ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " and " + ids[-1]


def _checks(n: int) -> str:
    return f"{n} check{'' if n == 1 else 's'}"


# ----------------------------------------------------------------------------- rule limits

_BOUND = re.compile(r"([≥≤])\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)")


@dataclass(frozen=True)
class Limits:
    relative: bool
    low: float | None = None
    high: float | None = None


def limits_of(v: Verdict) -> Limits:
    """The rule behind a verdict, read back from its threshold text (see ``rules.py``)."""
    relative = "baseline" in v.threshold or "Δ" in v.threshold or v.delta is not None
    low = high = None
    for op, num in _BOUND.findall(v.threshold):
        if op == "≥":
            low = float(num)
        else:
            high = float(num)
    return Limits(relative, low, high)


def requirement(metric: str, lim: Limits) -> str:
    """The rule as a short phrase: 'at least 85%', 'at most 1 point lower'."""
    if lim.relative:
        parts = []
        if lim.low is not None:
            amt = _limit_amount(metric, lim.low)
            parts.append(
                f"at most {amt} lower"
                if lim.low < 0
                else f"at least {amt} higher"
                if lim.low > 0
                else "not lower"
            )
        if lim.high is not None:
            amt = _limit_amount(metric, lim.high)
            parts.append(
                f"at most {amt} higher"
                if lim.high > 0
                else f"at least {amt} lower"
                if lim.high < 0
                else "not higher"
            )
        return " and ".join(parts) or "compared with the baseline"
    if lim.low is not None and lim.high is not None:
        return f"between {_limit_level(metric, lim.low)} and {_limit_level(metric, lim.high)}"
    if lim.low is not None:
        return f"at least {_limit_level(metric, lim.low)}"
    if lim.high is not None:
        return f"at most {_limit_level(metric, lim.high)}"
    return ""


def _limit_phrase(metric: str, lim: Limits) -> str:
    """The rule inside a sentence: 'the allowed drop is 1 point', 'the maximum is 0.08'."""
    parts = []
    if lim.relative:
        if lim.low is not None:
            amt = _limit_amount(metric, lim.low)
            parts.append(
                f"the allowed drop is {amt}"
                if lim.low < 0
                else f"it must be at least {amt} higher"
                if lim.low > 0
                else "it may not be lower"
            )
        if lim.high is not None:
            amt = _limit_amount(metric, lim.high)
            parts.append(
                f"the allowed rise is {amt}"
                if lim.high > 0
                else f"it must be at least {amt} lower"
                if lim.high < 0
                else "it may not be higher"
            )
    else:
        if lim.low is not None:
            parts.append(f"the minimum is {_limit_level(metric, lim.low)}")
        if lim.high is not None:
            parts.append(f"the maximum is {_limit_level(metric, lim.high)}")
    return " and ".join(parts)


def _side(metric: str, v: float) -> str:
    amt = fmt_amount(metric, v, words=True)
    return amt if _is_zero(amt) else f"{amt} {'below' if v < 0 else 'above'}"


def explain(v: Verdict) -> str:
    """One check that did not pass, as a sentence a non-statistician can follow."""
    lim = limits_of(v)
    name = metric_name(v.metric)
    if v.observed is None or (lim.relative and v.delta is None):
        return f"{name} could not be checked: {v.reason}."
    if lim.relative:
        side = _side(v.metric, v.delta)
        measured = "level with the baseline" if _is_zero(side) else f"{side} the baseline"
        rng = (
            f"{_side(v.metric, v.delta_ci95[0])} to {_side(v.metric, v.delta_ci95[1])}"
            if v.delta_ci95
            else None
        )
    else:
        measured = fmt_value(v.metric, v.observed)
        rng = (
            f"{fmt_value(v.metric, v.ci95[0])} to {fmt_value(v.metric, v.ci95[1])}"
            if v.ci95
            else None
        )
    text = f"{name} is {measured}"
    rule = _limit_phrase(v.metric, lim)
    if rule:
        text += f"; {rule}"
    if v.status == "inconclusive" and rng:
        text += f", and the 95% range ({rng}) crosses that limit"
    return text + "."


# ----------------------------------------------------------------------------- the decision


@dataclass(frozen=True)
class _Why:
    best: str  # 'gives the best balance of quality and speed'
    better: str  # 'gives a better balance of quality and speed'


def _why(d: GateDecision) -> _Why:
    p = d.pareto
    if p is None:  # no quality axis: the gate releases the cheapest passing run
        return _Why("has the lowest total cost", "has a lower total cost")
    x = metric_name(p.x_metric, start=False)
    axis = "speed" if p.x_metric.endswith("_ms") else "cost" if p.x_metric.endswith("_usd") else x
    if d.selection == "knee":
        return _Why(
            f"gives the best balance of quality and {axis}",
            f"gives a better balance of quality and {axis}",
        )
    if d.selection == "best_quality":
        q, hi = metric_name(p.y_metric, start=False), p.y_higher_is_better
        return _Why(
            f"has the {'highest' if hi else 'lowest'} {q}",
            f"has a {'higher' if hi else 'lower'} {q}",
        )
    if d.selection == "cheapest":
        return _Why(f"has the lowest {x}", f"has a lower {x}")
    picked = f"was picked by the policy's '{d.selection}' rule"
    return _Why(picked, picked)


def _headline(d: GateDecision, why: _Why) -> tuple[str, str, str]:
    """(icon, headline, lede) for the top of the page."""
    by = {s: [r.run_id for r in d.runs if r.status == s] for s in STATUS_LABEL}
    n = len(d.runs)
    if d.released:
        run = next(r for r in d.runs if r.run_id == d.released)
        lede = f"{d.released} passed all {_checks(len(run.verdicts))}."
        if len(by["pass"]) > 1:
            lede += f" Of the {len(by['pass'])} candidates that passed, it {why.best}."
        elif n > 1:
            lede += f" It is the only one of the {n} candidates that did."
        return "pass", f"Release {d.released}", lede
    if n == 1:
        lede = "The candidate did not pass every check, so nothing is released."
    else:
        lede = f"None of the {n} candidates passed every check, so nothing is released."
    inc, fail = by["inconclusive"], by["fail"]
    if inc:
        lede += f" {_names(inc)} {'is' if len(inc) == 1 else 'are'} too close to call."
    if len(fail) == 1:
        run = next(r for r in d.runs if r.run_id == fail[0])
        k = sum(v.status == "fail" for v in run.verdicts)
        lede += f" {fail[0]} failed {_checks(k)}."
    elif fail:
        lede += f" {_names(fail)} each failed at least one check."
    return ("fail" if fail else "inconclusive"), "No release", lede


def _summary(run: RunDecision, d: GateDecision, why: _Why) -> str:
    """Why this candidate got its result, in a sentence or three."""
    n = len(run.verdicts)
    fails = [v for v in run.verdicts if v.status == "fail"]
    incs = [v for v in run.verdicts if v.status == "inconclusive"]
    if not fails and not incs:
        if d.released == run.run_id:
            if sum(r.status == "pass" for r in d.runs) == 1:
                return f"Passed all {_checks(n)}, the only candidate that did, so it is released."
            return f"Passed all {_checks(n)}. Released because it {why.best}."
        if d.released:
            return f"Passed all {_checks(n)}. {d.released} was released instead: it {why.better}."
        return f"Passed all {_checks(n)}."
    shown = fails or incs
    lead = (
        f"Failed {len(fails)} of {_checks(n)}."
        if fails
        else (f"Too close to call on {len(incs)} of {_checks(n)}.")
    )
    out = [lead, *(explain(v) for v in shown[:2])]
    if len(shown) > 2:
        out.append(f"{len(shown) - 2} more under Exact numbers.")
    if fails and incs:
        out.append(
            "Another check is too close to call."
            if len(incs) == 1
            else f"{len(incs)} other checks are too close to call."
        )
    return " ".join(out)


def _ordered(d: GateDecision) -> list[RunDecision]:
    """Released first, then passed, inconclusive and failed; ties keep the gate's order."""
    return sorted(d.runs, key=lambda r: 0 if r.run_id == d.released else _ORDER.get(r.status, 9))


# ----------------------------------------------------------------------------- icons

_GLYPH = {
    "pass": '<path d="M4.6 8.4l2.1 2.1 4.7-4.9" class="glyph"/>',
    "fail": '<path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" class="glyph"/>',
    "inconclusive": '<path d="M5 8h6" class="glyph dark"/>',
    "warn": '<path d="M8 4.6v4.2M8 11.2v.2" class="glyph dark"/>',
    "info": '<path d="M8 7.4v4M8 4.8v.2" class="glyph"/>',
}


def icon(kind: str, size: int = 16) -> str:
    return (
        f'<svg class="ico {kind}" viewBox="0 0 16 16" width="{size}" height="{size}" '
        f'aria-hidden="true"><circle cx="8" cy="8" r="7.2"/>{_GLYPH[kind]}</svg>'
    )


def badge(status: str, label: str | None = None) -> str:
    return f'<span class="badge">{icon(status)}{e(label or STATUS_LABEL[status])}</span>'


# ----------------------------------------------------------------------------- the checks table


def _breakable(text: str) -> str:
    """Escape text and let it wrap only after '/' and '-' (model ids are long)."""
    return e(text).replace("/", "/<wbr>").replace("-", "-<wbr>")


BASELINE_BADGE = '<span class="badge">Baseline</span>'


def _model_cell(run: RunSummary, result: str) -> str:
    """Name, result and base model in one cell, so the checks get the table's width."""
    sub = f'<span class="sub">{_breakable(run.base_model)}</span>' if run.base_model else ""
    return f'<span class="name">{e(run.run_id)}</span><span class="res">{result}</span>{sub}'


def _base_value(d: GateDecision, metric: str, task: str | None) -> float | None:
    b = d.baseline
    if b is None:
        return None
    if metric == "p95_latency_ms":
        return b.p95_latency_ms
    if metric == "total_usd":
        return b.total_usd
    for res in b.results:
        if res.task_id == task and metric in res.metrics:
            return res.metrics[metric].value
    return None


def _columns(d: GateDecision) -> list[tuple[tuple[str, str | None], Verdict]]:
    """One column per (rule, task), in policy order, each with a representative verdict."""
    cols: dict[tuple[str, str | None], Verdict] = {}
    for run in d.runs:
        for v in run.verdicts:
            cols.setdefault((v.rule_id, v.task), v)
    return list(cols.items())


def _check_title(v: Verdict, multi_task: bool) -> tuple[str, str]:
    lim = limits_of(v)
    title = metric_name(v.metric) + (" vs baseline" if lim.relative else "")
    if multi_task and v.task:
        title += f" on {v.task}"
    return title, requirement(v.metric, lim)


def _cell_text(v: Verdict) -> str:
    lim = limits_of(v)
    if v.observed is None:
        return "no data"
    if lim.relative:
        return "no baseline" if v.delta is None else fmt_delta(v.metric, v.delta)
    return fmt_value(v.metric, v.observed)


def _checks_table(d: GateDecision, order: list[RunDecision], why: _Why) -> str:
    cols = _columns(d)
    multi_task = len({key[1] for key, _ in cols if key[1]}) > 1
    titles = {key: _check_title(v, multi_task) for key, v in cols}
    head = '<th scope="col">Model and result</th>' + "".join(
        f'<th scope="col">{e(t)}<span class="limit">{e(r)}</span></th>' for t, r in titles.values()
    )
    span = 1 + len(cols)
    rows = []
    for run in order:
        verdicts = {(v.rule_id, v.task): v for v in run.verdicts}
        released = run.run_id == d.released
        cells = []
        for key, _ in cols:
            v = verdicts.get(key)
            label = e(f"{titles[key][0]}, {titles[key][1]}".rstrip(", "))
            if v is None:
                cells.append(f'<td data-label="{label}"><span class="cell muted">–</span></td>')
                continue
            cells.append(
                f'<td data-label="{label}"><span class="cell">{icon(v.status)}'
                f"{e(_cell_text(v))}</span></td>"
            )
        result = badge(run.status, "Released" if released else None)
        cls = " released" if released else ""
        rows.append(
            f'<tr class="cand{cls}"><th scope="row">{_model_cell(run, result)}</th>'
            f"{''.join(cells)}</tr>"
            f'<tr class="why{cls}"><td colspan="{span}">{e(_summary(run, d, why))}</td></tr>'
        )
    if d.baseline is not None:
        b = d.baseline
        cells = []
        for key, v in cols:
            value = (
                v.baseline_value
                if v.baseline_value is not None
                else _base_value(d, v.metric, key[1])
            )
            label = e(f"{titles[key][0]}, {titles[key][1]}".rstrip(", "))
            cells.append(
                f'<td data-label="{label}"><span class="cell">{e(fmt_value(v.metric, value))}'
                "</span></td>"
            )
        rows.append(
            f'<tr class="base"><th scope="row">{_model_cell(b, BASELINE_BADGE)}</th>'
            f"{''.join(cells)}</tr>"
            f'<tr class="why base"><td colspan="{span}">The reference model: each candidate '
            "is compared with it.</td></tr>"
        )
    key = (
        f'<p class="key"><span>{icon("pass")}Passed: the whole 95% range is inside the '
        f"limit</span><span>{icon('inconclusive')}Inconclusive: the range crosses the limit, "
        f"so the test set cannot tell</span><span>{icon('fail')}Failed: the whole range is "
        "outside the limit</span></p>"
    )
    return (
        f'<div class="table-wrap"><table class="checks"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>{key}"
    )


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


def _ref_text(label: str, metric: str, value: float) -> str:
    if label.startswith("min "):
        return f"minimum {_limit_level(metric, value)}"
    if label.startswith("max "):
        return f"maximum {_limit_level(metric, value)}"
    return f"limit vs baseline: {fmt_value(metric, value)}"


def _svg_status(kind: str, x: float, y: float) -> str:
    return (
        f'<g class="ico {kind}" transform="translate({x - 6:.1f} {y - 6:.1f}) scale(0.75)">'
        f'<circle cx="8" cy="8" r="7.2"/>{_GLYPH[kind]}</g>'
    )


def _point_notes(pt: ParetoPoint) -> list[str]:
    return [
        t
        for t, on in (
            ("released", pt.released),
            ("best balance", pt.knee and not pt.released),
            ("best trade-off", pt.frontier and not pt.knee and not pt.released),
            ("outdone on both axes", pt.dominated),
        )
        if on
    ]


def _chart(p: ParetoSummary) -> tuple[str, list[str], list[str]]:
    """The scatter, the legend keys it uses, and sentences about limits left off the chart."""
    pts = [pt for pt in p.points if pt.x is not None and pt.y is not None]
    if not pts:
        return (
            '<p class="note">No model reports both values, so there is nothing to plot.</p>',
            [],
            [],
        )
    W, H, ML, MR, MT, MB = 760, 400, 64, 24, 20, 58
    log = p.x_scale == "log" and all(pt.x > 0 for pt in pts)

    def tx(v: float) -> float:
        return math.log10(v) if log else v

    xs = [tx(pt.x) for pt in pts]
    ys = [pt.y for pt in pts] + [c for pt in pts if pt.y_ci95 for c in pt.y_ci95]
    x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
    x_span, y_span = (x_hi - x_lo) or 1.0, (y_hi - y_lo) or 0.05
    shown, off = [], []
    for ref in p.references:
        if ref.axis == "x" and log and ref.value <= 0:
            off.append(ref)
            continue
        v = tx(ref.value) if ref.axis == "x" else ref.value
        lo, hi, span = (x_lo, x_hi, x_span) if ref.axis == "x" else (y_lo, y_hi, y_span)
        if lo - span <= v <= hi + span:  # near the data: widen the axis to show it
            shown.append(ref)
            if ref.axis == "x":
                x_lo, x_hi = min(x_lo, v), max(x_hi, v)
            else:
                y_lo, y_hi = min(y_lo, v), max(y_hi, v)
        else:
            off.append(ref)
    xpad = (x_hi - x_lo) * 0.08 if x_hi > x_lo else (0.3 if log else max(abs(x_lo) * 0.2, 1e-3))
    ypad = (y_hi - y_lo) * 0.08 if y_hi > y_lo else 0.05
    x0, x1, y0, y1 = x_lo - xpad, x_hi + xpad, y_lo - ypad, y_hi + ypad
    if y_lo >= 0 and y_hi <= 1:
        y0, y1 = max(0.0, y0), min(1.0, y1)

    def sx(v: float) -> float:
        return ML + (tx(v) - x0) / (x1 - x0) * (W - ML - MR)

    def sy(v: float) -> float:
        return MT + (y1 - v) / (y1 - y0) * (H - MT - MB)

    x_name, y_name = metric_name(p.x_metric), metric_name(p.y_metric)
    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="group" '
        f'aria-label="{e(y_name)} against {e(x_name)} for each model">'
    ]
    for t in _linear_ticks(y0, y1):
        y = sy(t)
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(
            f'<text class="tick" x="{ML - 8}" y="{y + 4:.1f}" text-anchor="end">{t:g}</text>'
        )
    for t in _log_ticks(x0, x1) if log else _linear_ticks(x0, x1):
        x = sx(t)
        out.append(
            f'<line class="tickmark" x1="{x:.1f}" x2="{x:.1f}" y1="{H - MB}" y2="{H - MB + 5}"/>'
            f'<text class="tick" x="{x:.1f}" y="{H - MB + 19}" text-anchor="middle">'
            f"{e(fmt_axis(p.x_metric, t))}</text>"
        )
    out.append(f'<line class="axis" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/>')
    out.append(f'<line class="axis" x1="{ML}" x2="{ML}" y1="{MT}" y2="{H - MB}"/>')
    x_title = _axis_title(p.x_metric) + (", log scale" if log else "") + ", lower is better"
    out.append(
        f'<text class="axis-title" x="{(ML + W - MR) / 2:.1f}" y="{H - 12}" '
        f'text-anchor="middle">{e(x_title)}</text>'
    )
    y_title = (
        f"{y_name}{' on ' + p.task if p.task else ''}, "
        f"{'higher' if p.y_higher_is_better else 'lower'} is better"
    )
    out.append(
        f'<text class="axis-title" transform="translate(16 {(MT + H - MB) / 2:.1f}) '
        f'rotate(-90)" text-anchor="middle">{e(y_title)}</text>'
    )

    keys: list[str] = []
    boxes: list[tuple[float, float, float, float]] = []
    for ref in shown:  # policy limits: dashed, named at the end
        metric = p.y_metric if ref.axis == "y" else p.x_metric
        text = e(_ref_text(ref.label, metric, ref.value))
        if ref.axis == "y":
            y = sy(ref.value)
            out.append(
                f'<line class="ref" x1="{ML}" x2="{W - MR}" y1="{y:.1f}" y2="{y:.1f}"/>'
                f'<text class="ref-label" x="{W - MR - 4}" y="{y - 6:.1f}" '
                f'text-anchor="end">{text}</text>'
            )
            boxes.append((ML, y - 4, W - MR, y + 4))
            boxes.append((W - MR - 7 * len(text) - 8, y - 20, W - MR, y - 2))
        else:
            x = sx(ref.value)
            out.append(
                f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{MT}" y2="{H - MB}"/>'
                f'<text class="ref-label" x="{x + 5:.1f}" y="{MT + 12}">{text}</text>'
            )
            boxes.append((x - 4, MT, x + 4, H - MB))
    if shown:
        keys.append("limit")

    front = sorted((pt for pt in pts if pt.frontier), key=lambda pt: pt.x)
    if len(front) > 1:
        coords = " ".join(f"{sx(pt.x):.1f},{sy(pt.y):.1f}" for pt in front)
        out.append(f'<polyline class="frontier" points="{coords}"/>')
        keys.append("frontier")

    for pt in pts:
        if pt.y_ci95:
            x, ya, yb = sx(pt.x), sy(pt.y_ci95[0]), sy(pt.y_ci95[1])
            out.append(
                f'<path class="ci" d="M{x:.1f} {ya:.1f}V{yb:.1f}'
                f'M{x - 4:.1f} {ya:.1f}h8M{x - 4:.1f} {yb:.1f}h8"/>'
            )
    if any(pt.y_ci95 for pt in pts):
        keys.append("range")

    # Labels: try right of the mark, then above-right, below-right, left; keep the first spot
    # that collides with no placed label, no limit line, no other mark and stays on the canvas.
    # A label moved off its mark gets a hairline leader.
    marks = [(sx(q.x), sy(q.y)) for q in pts]
    spots = [
        (14, 0, 1),
        (12, -24, 1),
        (12, 24, 1),
        (-14, 0, -1),
        (-12, -24, -1),
        (-12, 24, -1),
        (12, -40, 1),
        (12, 40, 1),
        (-12, -40, -1),
        (-12, 40, -1),
    ]
    for pt in sorted(pts, key=lambda q: (sy(q.y), q.run_id)):
        x, y = sx(pt.x), sy(pt.y)
        tagged = pt.is_baseline and "baseline" not in pt.run_id.lower()
        text = pt.run_id + (" (baseline)" if tagged else "")
        has_icon = not pt.is_baseline and pt.status in _GLYPH
        width = 7.0 * len(text) + (18 if has_icon else 4)
        chosen = (spots[0], x + spots[0][0])
        for dx, dy, side in spots:
            left = x + dx if side > 0 else x + dx - width
            box = (left, y + dy - 12, left + width, y + dy + 6)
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
                chosen = ((dx, dy, side), left)
                break
        (dx, dy, side), left = chosen
        boxes.append((left, y + dy - 12, left + width, y + dy + 6))
        if dy:
            ex = x + dx - (3 if side > 0 else -3)
            out.append(
                f'<line class="leader" x1="{x:.1f}" y1="{y + (6 if dy > 0 else -6):.1f}" '
                f'x2="{ex:.1f}" y2="{y + dy - 4:.1f}"/>'
            )
        tx0 = left + (16 if has_icon else 2)
        if has_icon:
            out.append(_svg_status(pt.status, left + 6, y + dy - 4))
        out.append(
            f'<text class="pt-label{" base" if pt.is_baseline else ""}" x="{tx0:.1f}" '
            f'y="{y + dy:.1f}">{e(text)}</text>'
        )

    for pt in pts:
        x, y = sx(pt.x), sy(pt.y)
        if pt.is_baseline:
            mark = (
                f'<rect class="mk baseline" x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" '
                f'height="11" transform="rotate(45 {x:.1f} {y:.1f})"/>'
            )
            keys.append("baseline")
        elif pt.dominated:
            mark = f'<circle class="mk dominated" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>'
            keys.append("dominated")
        else:
            kind = "released" if pt.released else "other"
            mark = f'<circle class="mk {kind}" cx="{x:.1f}" cy="{y:.1f}" r="6"/>'
            keys.append("released" if pt.released else "candidate")
        if pt.released:
            mark = f'<circle class="halo" cx="{x:.1f}" cy="{y:.1f}" r="11"/>' + mark
        elif pt.knee:
            mark = f'<circle class="halo knee" cx="{x:.1f}" cy="{y:.1f}" r="11"/>' + mark
            keys.append("knee")
        value = fmt_value(p.y_metric, pt.y)
        if pt.y_ci95:
            lo, hi = (fmt_value(p.y_metric, c) for c in pt.y_ci95)
            value += f" (95% range {lo} to {hi})"
        result = "baseline" if pt.is_baseline else STATUS_LABEL.get(pt.status, pt.status)
        tip = [
            f"{y_name} {value}",
            pt.run_id,
            f"{x_name} {fmt_value(p.x_metric, pt.x)}",
            ", ".join([result, *_point_notes(pt)]),
        ]
        out.append(
            f'<g class="pt" tabindex="0" role="img" aria-label="{e(", ".join(tip))}" '
            f'data-tip=\'{e(json.dumps(tip))}\'><circle class="hit" cx="{x:.1f}" '
            f'cy="{y:.1f}" r="13"/>{mark}</g>'
        )
    out.append("</svg>")

    notes = []
    for ref in off:
        metric = p.y_metric if ref.axis == "y" else p.x_metric
        text = _ref_text(ref.label, metric, ref.value)
        vals = [pt.x for pt in pts] if ref.axis == "x" else [pt.y for pt in pts]
        if ref.label.startswith("max ") and all(v <= ref.value for v in vals):
            notes.append(f"The {text} limit is off the chart; every model is under it.")
        elif ref.label.startswith("min ") and all(v >= ref.value for v in vals):
            notes.append(f"The {text} limit is off the chart; every model is above it.")
        else:
            notes.append(f"The {text} limit is outside the plotted range.")
    order = ["released", "candidate", "dominated", "baseline", "knee", "frontier", "range"]
    order.append("limit")
    present = [k for k in order if k in keys]
    return "".join(out), present, notes


_LEGEND = {
    "released": ('<circle class="mk released" cx="9" cy="8" r="5"/>', "released"),
    "candidate": ('<circle class="mk other" cx="9" cy="8" r="5"/>', "candidate"),
    "dominated": (
        '<circle class="mk dominated" cx="9" cy="8" r="4.5"/>',
        "outdone by another model on both axes",
    ),
    "baseline": (
        '<rect class="mk baseline" x="4.5" y="3.5" width="9" height="9" '
        'transform="rotate(45 9 8)"/>',
        "baseline",
    ),
    "knee": ('<circle class="halo knee" cx="9" cy="8" r="6"/>', "best balance"),
    "frontier": ('<line class="frontier" x1="1" x2="17" y1="8" y2="8"/>', "best trade-offs"),
    "range": ('<path class="ci" d="M9 2.5V13.5M6.5 2.5h5M6.5 13.5h5"/>', "95% range"),
    "limit": ('<line class="ref" x1="1" x2="17" y1="8" y2="8"/>', "limit from the policy"),
}


def _legend(keys: list[str]) -> str:
    return (
        '<ul class="legend">'
        + "".join(
            f'<li><svg viewBox="0 0 18 16" width="18" height="16" aria-hidden="true">'
            f"{_LEGEND[k][0]}</svg>{e(_LEGEND[k][1])}</li>"
            for k in keys
        )
        + "</ul>"
    )


def _chart_table(p: ParetoSummary) -> str:
    rows = []
    for pt in p.points:
        y = fmt_value(p.y_metric, pt.y)
        if pt.y_ci95:
            y += (
                f" ({fmt_value(p.y_metric, pt.y_ci95[0])} to {fmt_value(p.y_metric, pt.y_ci95[1])})"
            )
        result = "Baseline" if pt.is_baseline else STATUS_LABEL.get(pt.status, pt.status)
        rows.append(
            f'<tr><th scope="row">{e(pt.run_id)}</th>'
            f'<td class="num">{e(fmt_value(p.x_metric, pt.x))}</td><td class="num">{e(y)}</td>'
            f"<td>{e(result)}</td><td>{e(', '.join(_point_notes(pt)))}</td></tr>"
        )
    return (
        f'<div class="table-wrap"><table class="exact"><thead><tr><th scope="col">Model</th>'
        f'<th scope="col" class="num">{e(metric_name(p.x_metric))}</th>'
        f'<th scope="col" class="num">{e(metric_name(p.y_metric))} (95% range)</th>'
        '<th scope="col">Result</th><th scope="col">Notes</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _chart_section(d: GateDecision) -> str:
    p = d.pareto
    if p is None:
        return ""
    svg, keys, off = _chart(p)
    x = metric_name(p.x_metric, start=False)
    axis = "speed" if p.x_metric.endswith("_ms") else "cost" if p.x_metric.endswith("_usd") else x
    q = metric_name(p.y_metric) + (f" on {p.task}" if p.task else "")
    caption = " ".join(
        [
            "Each dot is one model; bars show the 95% range of its score.",
            *off,
            "Hover over or focus a dot to see its numbers.",
        ]
    )
    return (
        f'<section aria-labelledby="h-chart"><h2 id="h-chart">Quality and {e(axis)}</h2>'
        f'<p class="intro">Quality is {e(q)}; {e(axis)} is {e(x)}. The best models sit high '
        f"and to the left.</p><figure>{svg}{_legend(keys)}<figcaption>{e(caption)}"
        '</figcaption></figure><details class="inline"><summary>Show the chart as a table'
        f"</summary>{_chart_table(p)}</details></section>"
    )


# ----------------------------------------------------------------------------- notes & appendix


def _notes_section(d: GateDecision) -> str:
    def item(c) -> str:
        src = _SOURCES.get(c.source, c.source)
        kind = "warn" if c.severity == "warn" else "info"
        text = c.message[:1].upper() + c.message[1:]
        if not text.endswith((".", "!", "?")):
            text += "."
        return f'<li>{icon(kind)}<span>{e(text)} <span class="src">({e(src)})</span></span></li>'

    warns = [c for c in d.caveats if c.severity == "warn"]
    infos = [c for c in d.caveats if c.severity != "warn"]
    if not warns and not infos:
        return ""
    body = (
        f'<ul class="notes">{"".join(item(c) for c in warns)}</ul>'
        if warns
        else '<p class="intro">Nothing that needs attention.</p>'
    )
    if infos:
        label = f"{len(infos)} more note{'' if len(infos) == 1 else 's'}"
        if not warns:
            label = f"Show {len(infos)} note{'' if len(infos) == 1 else 's'}"
        body += (
            f'<details class="inline"><summary>{e(label)}</summary><ul class="notes">'
            f"{''.join(item(c) for c in infos)}</ul></details>"
        )
    return (
        '<section aria-labelledby="h-notes"><h2 id="h-notes">Before you rely on this</h2>'
        f"{body}</section>"
    )


def _measured(v: Verdict) -> str:
    if v.observed is None:
        return v.reason
    text = fmt_value(v.metric, v.observed)
    if v.ci95:
        text += f" ({fmt_value(v.metric, v.ci95[0])} to {fmt_value(v.metric, v.ci95[1])})"
    return text


def _difference(v: Verdict) -> str:
    if v.delta is None:
        return "–"
    text = fmt_delta(v.metric, v.delta)
    if v.delta_ci95:
        text += (
            f" ({fmt_delta(v.metric, v.delta_ci95[0])} to {fmt_delta(v.metric, v.delta_ci95[1])})"
        )
    return text


def _exact_section(d: GateDecision, order: list[RunDecision]) -> str:
    multi_task = len({v.task for r in d.runs for v in r.verdicts if v.task}) > 1
    blocks = []
    for run in order:
        rows = []
        for v in run.verdicts:
            title, req = _check_title(v, multi_task)
            rows.append(
                f'<tr><th scope="row">{e(title)}</th><td>{e(req)}</td>'
                f'<td class="num">{e(_measured(v))}</td><td class="num">{e(_difference(v))}</td>'
                f"<td>{badge(v.status)}</td></tr>"
            )
        released = " (released)" if run.run_id == d.released else ""
        evidence = f"results from {run.evidence}" if run.evidence else "no results file"
        blocks.append(
            f"<h3>{e(run.run_id + released)}</h3>"
            f'<p class="note">{e(evidence)}; run file <code>{e(run.run_ref)}</code></p>'
            '<div class="table-wrap"><table class="exact"><thead><tr>'
            '<th scope="col">Check</th><th scope="col">Limit</th>'
            '<th scope="col" class="num">Measured (95% range)</th>'
            '<th scope="col" class="num">Difference from baseline (95% range)</th>'
            '<th scope="col">Result</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )
    methods = sorted({v.ci_method for r in d.runs for v in r.verdicts if v.ci_method})
    method_text = "; ".join(
        "point: measured once, no range" if m == "point" else m for m in methods
    )
    return (
        '<details class="more" id="exact"><summary>Exact numbers for every check</summary>'
        '<div class="body"><p class="intro">A range is the 95% confidence interval from '
        "bootstrapping the test set. A check passes only when the whole range is inside its "
        "limit; a range that crosses the limit is inconclusive, never a silent pass.</p>"
        f"{''.join(blocks)}"
        + (f'<p class="note">How ranges were computed: {e(method_text)}.</p>' if methods else "")
        + "</div></details>"
    )


def _audit_section(d: GateDecision, why: _Why) -> str:
    rules = "".join(f"<li><code>{e(r)}</code></li>" for r in d.policy.get("rules_described", []))
    inputs = "".join(
        f"<tr><td>{e(i.role)}</td><td><code>{e(i.path)}</code></td>"
        f'<td><code title="{e(i.sha256)}">{e(i.sha256[:16])}…</code></td></tr>'
        for i in d.inputs
    )
    sig = d.signature
    if sig is None:
        sig_html = "<p>Not signed.</p>"
    else:
        who = (
            f"HMAC-SHA256 with key <code>{e(sig.key_id)}</code>"
            if sig.key_id
            else "SHA-256 digest: detects edits, but anyone can recompute it (set "
            "<code>MODELGATE_SIGNING_KEY</code> to sign with a key)"
        )
        sig_html = f'<p>{who}.</p><p class="sig"><code>{e(sig.value)}</code></p>'
    bootstrap = d.policy.get("bootstrap") or {}
    boot = (
        f"{bootstrap.get('n_boot')} bootstrap resamples, seed {bootstrap.get('seed')}"
        if bootstrap
        else ""
    )
    facts = [
        ("Policy file", f"<code>{e(d.policy_ref)}</code>"),
        ("Rules", f'<ul class="rules">{rules}</ul>' if rules else "–"),
        ("Release choice", e(f"the passing candidate that {why.best} ({d.selection})")),
        ("Statistics", e(boot) if boot else "–"),
        ("Exit code", e(f"{d.exit_code}: {EXIT_MEANING.get(d.exit_code, '')}")),
        ("Generated", e(d.created_at)),
    ]
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts)
    return (
        '<details class="more" id="audit"><summary>Policy and audit record</summary>'
        f'<div class="body"><dl class="facts wide">{dl}</dl><h3>Inputs</h3>'
        '<div class="table-wrap"><table class="exact"><thead><tr><th scope="col">Role</th>'
        '<th scope="col">File</th><th scope="col">SHA-256</th></tr></thead>'
        f"<tbody>{inputs}</tbody></table></div><h3>Signature</h3>{sig_html}"
        '<p class="note">To check this page, run <code>modelgate gate verify release.html</code>. '
        "It re-checks the signature and that the page re-renders byte-for-byte from the "
        "decision embedded in it.</p></div></details>"
    )


def _facts(d: GateDecision) -> str:
    rows: list[tuple[str, str]] = []
    b = d.baseline
    if b is not None:
        rows.append(("Baseline", b.run_id + (f" ({b.base_model})" if b.base_model else "")))
    sizes: dict[str, int] = {}
    for run in [*([b] if b else []), *d.runs]:
        for res in run.results:
            sizes.setdefault(res.task_id, res.n)
    if sizes:
        rows.append(("Test set", "; ".join(f"{n:,} examples ({t})" for t, n in sizes.items())))
    rows.append(("Generated", _when(d.created_at)))
    return (
        '<dl class="facts">' + "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows) + "</dl>"
    )


# ----------------------------------------------------------------------------- page

CSS = """
.viz-root{color-scheme:light;--page:#ffffff;--ink:#191919;--ink-2:#666666;--rule:#e7e7e7;
--axis:#c2c2c2;--tint:#f1f6fd;--accent:#257de0;--muted-mark:#666666;--good:#0aac23;
--warning:#fbb315;--critical:#dc3c3d;--ink-on-fill:#ffffff;--ink-on-warning:#0b0b0b;
--serif:Charter,"Bitstream Charter","Iowan Old Style",Georgia,serif;
--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--page:#191919;--ink:#efefef;--ink-2:#9c9c9c;--rule:#303030;--axis:#474747;
--tint:#1c2531;--accent:#338ced;--muted-mark:#9c9c9c}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#191919;--ink:#efefef;
--ink-2:#9c9c9c;--rule:#303030;--axis:#474747;--tint:#1c2531;--accent:#338ced;
--muted-mark:#9c9c9c}
*{box-sizing:border-box}
body.viz-root{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 var(--sans);
-webkit-text-size-adjust:100%}
main{max-width:940px;margin:0 auto;padding:24px 28px 96px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.letterhead{display:flex;justify-content:space-between;align-items:center;gap:16px;
font-size:13px;color:var(--ink-2);margin-bottom:44px}
button.theme{background:none;border:1px solid var(--rule);color:var(--ink-2);border-radius:6px;
padding:4px 10px;font:inherit;cursor:pointer}
button.theme:hover{color:var(--ink);border-color:var(--axis)}
.decision{display:grid;grid-template-columns:44px minmax(0,1fr);column-gap:18px}
.decision>.ico{width:44px;height:44px;margin-top:3px}
h1{font:700 40px/1.12 var(--serif);letter-spacing:-0.01em;margin:0;overflow-wrap:anywhere}
.lede{font-size:17px;line-height:1.5;margin:12px 0 0;max-width:62ch}
.facts{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:4px 24px;
margin:26px 0 0;font-size:14px}
.facts dt{color:var(--ink-2)}.facts dd{margin:0;overflow-wrap:anywhere}
.facts.wide{margin:0 0 8px}
section{margin-top:64px}
h2{font:700 24px/1.25 var(--serif);margin:0 0 6px}
h3{font:600 15px/1.4 var(--sans);margin:26px 0 2px}
.intro{color:var(--ink-2);margin:0 0 18px;max-width:68ch}
.note{font-size:13px;color:var(--ink-2);margin:6px 0 10px}
.muted{color:var(--ink-2)}
code{font:12.5px/1.5 var(--mono);overflow-wrap:anywhere}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%}
.checks{font-size:14px;font-variant-numeric:tabular-nums}
.checks thead th{text-align:left;vertical-align:bottom;font-weight:600;font-size:13px;
padding:0 10px 10px;border-bottom:1px solid var(--axis)}
.checks .limit{display:block;font-weight:400;color:var(--ink-2);font-size:12.5px;line-height:1.35}
.checks tbody th,.checks tbody td{text-align:left;vertical-align:top;font-weight:400;
padding:14px 10px 2px}
.checks tbody td{white-space:nowrap}
.checks .name{display:block;font-weight:600;white-space:nowrap}
.checks .res{display:block;margin:4px 0 3px;font-size:13.5px}
.checks .sub{display:block;font-size:12.5px;color:var(--ink-2);max-width:26ch}
.checks tr.why td{white-space:normal;color:var(--ink-2);padding:4px 10px 16px;
border-bottom:1px solid var(--rule)}
.checks tr.released th,.checks tr.released td{background:var(--tint)}
.checks tr.base th,.checks tr.base td,.checks tr.base .name{color:var(--ink-2)}
.checks tr.why.base td{border-bottom:none}
.cell,.badge{display:inline-flex;align-items:center;gap:7px;white-space:nowrap}
.badge{font-weight:600}
.key{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:13px;color:var(--ink-2);margin:14px 0 0}
.key span{display:inline-flex;align-items:center;gap:6px}
.ico circle{stroke:none}
.ico.pass circle{fill:var(--good)}.ico.fail circle{fill:var(--critical)}
.ico.inconclusive circle,.ico.warn circle{fill:var(--warning)}
.ico.info circle{fill:var(--ink-2)}
.ico .glyph{fill:none;stroke:var(--ink-on-fill);stroke-width:1.8;stroke-linecap:round;
stroke-linejoin:round}
.ico .glyph.dark{stroke:var(--ink-on-warning)}
.ico{flex:none}
figure{margin:0}
.chart{width:100%;height:auto;display:block;overflow:visible}
.chart .grid{stroke:var(--rule);stroke-width:1}
.chart .axis,.chart .tickmark{stroke:var(--axis);stroke-width:1}
.chart .tick{fill:var(--ink-2);font-size:11px;font-variant-numeric:tabular-nums}
.chart .axis-title{fill:var(--ink-2);font-size:12px}
.chart .ref,.legend .ref{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:6 4}
.chart .ref-label{fill:var(--ink-2);font-size:11px}
.frontier{fill:none;stroke:var(--axis);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ci{fill:none;stroke:var(--ink-2);stroke-width:1.5;opacity:.55}
.chart .leader{stroke:var(--axis);stroke-width:1}
.mk.released{fill:var(--accent);stroke:var(--page);stroke-width:2}
.mk.other{fill:var(--muted-mark);stroke:var(--page);stroke-width:2}
.mk.dominated{fill:var(--page);stroke:var(--muted-mark);stroke-width:2}
.mk.baseline{fill:var(--page);stroke:var(--ink-2);stroke-width:2}
.halo{fill:none;stroke:var(--accent);stroke-width:1.5}
.halo.knee{stroke:var(--ink-2);stroke-dasharray:3 3}
.chart .pt-label{fill:var(--ink);font-size:12px;font-weight:600}
.chart .pt-label.base{fill:var(--ink-2);font-weight:400}
.chart .hit{fill:transparent}
.chart .pt{cursor:default;outline:none}
.chart .pt:hover .mk,.chart .pt:focus .mk{filter:brightness(1.15)}
.chart .pt:focus-visible .hit{stroke:var(--accent);stroke-width:1.5}
.legend{list-style:none;padding:0;margin:10px 0 0;display:flex;flex-wrap:wrap;gap:6px 20px;
font-size:13px;color:var(--ink-2)}
.legend li{display:flex;align-items:center;gap:6px}
figcaption{font-size:13px;color:var(--ink-2);margin-top:8px;max-width:76ch}
details.inline{margin-top:14px}
details.inline>summary{cursor:pointer;color:var(--ink-2);font-size:13.5px}
details.inline[open]>summary{margin-bottom:8px}
ul.notes{list-style:none;margin:0;padding:0}
ul.notes li{display:grid;grid-template-columns:16px minmax(0,1fr);gap:12px;padding:7px 0;
max-width:76ch}
ul.notes li>.ico{margin-top:3px}
ul.notes .src{color:var(--ink-2);font-size:13px}
.appendix{margin-top:72px;border-bottom:1px solid var(--rule)}
details.more{border-top:1px solid var(--rule)}
details.more>summary{cursor:pointer;padding:16px 0;font:700 18px/1.3 var(--serif)}
details.more>.body{padding:0 0 28px}
.exact{font-size:13.5px;font-variant-numeric:tabular-nums}
.exact th,.exact td{text-align:left;vertical-align:top;padding:7px 14px 7px 0;
border-bottom:1px solid var(--rule)}
.exact thead th{color:var(--ink-2);font-weight:600;font-size:12.5px;
border-bottom-color:var(--axis)}
.exact tbody th{font-weight:400}
ul.rules{margin:0;padding:0;list-style:none}
.sig{word-break:break-all;margin:4px 0}
#tooltip{position:absolute;z-index:10;background:var(--page);border:1px solid var(--rule);
border-radius:8px;padding:8px 10px;box-shadow:0 4px 16px rgba(0,0,0,.14);pointer-events:none;
font-size:12px;max-width:300px}
#tooltip .tip-value{font-weight:650;font-size:13px;color:var(--ink)}
#tooltip .tip-label{color:var(--ink-2)}
@media (max-width:720px){
main{padding:18px 18px 72px}
.letterhead{margin-bottom:28px}
.decision{grid-template-columns:32px minmax(0,1fr);column-gap:12px}
.decision>.ico{width:32px;height:32px;margin-top:2px}
h1{font-size:30px}
.lede{font-size:16px}
section{margin-top:48px}
.checks thead{display:none}
.checks,.checks tbody,.checks tr,.checks th,.checks td{display:block;width:auto}
.checks tr.cand th{padding:14px 10px 6px}
.checks tr.base th{padding:16px 10px 6px}
.checks tbody td{display:flex;justify-content:space-between;align-items:baseline;gap:16px;
padding:3px 10px;white-space:normal}
.checks tbody td[data-label]::before{content:attr(data-label);color:var(--ink-2);
font-size:13px}
.checks tr.why td{display:block;padding:8px 10px 16px}
.checks .sub{max-width:none}
}
@media print{button.theme{display:none}main{max-width:none;padding:0}
section,.exact,.checks{break-inside:avoid-page}}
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
    var left=window.scrollX+r.right+8;
    if(left+tip.offsetWidth>window.scrollX+document.documentElement.clientWidth-8){
      left=window.scrollX+r.left-tip.offsetWidth-8;}
    tip.style.left=left+'px';tip.style.top=(window.scrollY+r.top-6)+'px';}
  function hide(){tip.hidden=true;}
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointerenter',function(){show(el);});
    el.addEventListener('pointerleave',hide);
    el.addEventListener('focus',function(){show(el);});
    el.addEventListener('blur',hide);});
  window.addEventListener('beforeprint',function(){
    document.querySelectorAll('details').forEach(function(d){d.open=true;});});
})();
"""


def render_html(d: GateDecision) -> str:
    why = _why(d)
    kind, headline, lede = _headline(d, why)
    order = _ordered(d)
    decision_json = embed(dumps(d).strip())
    title = f"ModelGate release report: {d.released or 'no release'}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="{FORMAT_META_NAME}" content="{REPORT_FORMAT}">
<title>{e(title)}</title>
<style>{CSS}</style>
</head>
<body class="viz-root">
<main>
<div class="letterhead"><span>ModelGate release report</span>
<button class="theme" id="theme-toggle" type="button">Light or dark</button></div>
<header class="decision">{icon(kind, 44)}<div><h1>{e(headline)}</h1>
<p class="lede">{e(lede)}</p>{_facts(d)}</div></header>
<section aria-labelledby="h-checks"><h2 id="h-checks">How each candidate did</h2>
<p class="intro">Every candidate is checked against the policy. Each column is one check
and the limit it sets.</p>
{_checks_table(d, order, why)}</section>
{_chart_section(d)}
{_notes_section(d)}
<div class="appendix">{_exact_section(d, order)}{_audit_section(d, why)}</div>
<div id="tooltip" role="tooltip" hidden></div>
</main>
<script type="application/json" id="modelgate-decision">{decision_json}</script>
<script>{JS}</script>
</body>
</html>
"""
