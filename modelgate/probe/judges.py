"""Pluggable LLM-judge interface and a deterministic offline ``StubJudge``.

A judge receives a rubric, the input, and either one candidate answer (pointwise: pass/fail
plus a score) or a list of options (pairwise: pick the best). Any class with a ``name`` and a
``judge(request) -> JudgeVerdict`` method works. Load your own with
``judge: "my_pkg.judges:ApiJudge"`` in the task spec; ``params`` go to its constructor.

``StubJudge`` is what tests and demos use. It needs no network and is deterministic:
* sentiment-like label sets: a word-lexicon judge. It is genuinely fallible (negation and
  sarcasm fool it), so calibration numbers are realistic rather than perfect;
* any other label set: reference-guided match with a fixed, hash-chosen error rate.
Biases can be injected (``position_bias``, ``verbosity_bias``) to prove calibration finds them.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..common.metrics import norm_label
from ..common.rng import stable_uniform
from ..common.text import normalize


@dataclass
class JudgeRequest:
    item_id: str
    rubric: str
    input: str
    candidate: str | None = None
    options: list[str] | None = None
    reference: str | None = None
    labels: list[str] = field(default_factory=list)


@dataclass
class JudgeVerdict:
    passed: bool | None
    score: float
    choice: int | None = None
    rationale: str = ""


@runtime_checkable
class Judge(Protocol):
    name: str

    def judge(self, request: JudgeRequest) -> JudgeVerdict: ...


POSITIVE_WORDS = frozenset(
    [
        "happy",
        "exceeded",
        "great",
        "love",
        "solid",
        "works",
        "stars",
        "impressed",
        "best",
        "excellent",
        "pleased",
        "sturdy",
        "reliable",
        "helpful",
        "perfectly",
        "better",
        "well",
        "recommended",
        "worth",
        "glad",
        "nice",
        "perfect",
    ]
)
NEGATIVE_WORDS = frozenset(
    [
        "disappointed",
        "stopped",
        "never",
        "poor",
        "sadly",
        "broke",
        "returned",
        "terrible",
        "cheap",
        "flimsy",
        "awful",
        "avoid",
        "frustrated",
        "failed",
        "worse",
        "cracked",
        "defective",
        "wobbly",
        "failing",
        "refund",
        "waste",
        "disappointing",
        "regret",
        "not",
        "bad",
        "hate",
        "fails",
        "problems",
    ]
)
_POLARITY = {"pos": "+", "positive": "+", "neg": "-", "negative": "-"}


def extract_label(text: str | None, labels: list[str]) -> str | None:
    """First token of ``text`` that names one of ``labels`` (case/punctuation-insensitive)."""
    if not text:
        return None
    wanted = {norm_label(lab): lab for lab in labels}
    normalized = normalize(text)
    if normalized in wanted:
        return wanted[normalized]
    for token in normalized.split():
        if token in wanted:
            return wanted[token]
    return None


class StubJudge:
    def __init__(
        self,
        position_bias: float = 0.0,
        verbosity_bias: float = 0.0,
        error_rate: float = 0.05,
        seed: int = 0,
    ):
        self.position_bias = position_bias
        self.verbosity_bias = verbosity_bias
        self.error_rate = error_rate
        self.seed = seed
        self.name = "stub"
        if position_bias or verbosity_bias:
            self.name = f"stub(position_bias={position_bias:g}, verbosity_bias={verbosity_bias:g})"

    # -- what the judge believes the right answer is
    def _believed(self, req: JudgeRequest) -> tuple[str | None, float, str]:
        polar = {_POLARITY.get(norm_label(lab)): lab for lab in req.labels}
        if req.labels and set(polar) == {"+", "-"}:
            tokens = normalize(req.input).split()
            pos = sum(t in POSITIVE_WORDS for t in tokens)
            neg = sum(t in NEGATIVE_WORDS for t in tokens)
            if pos == neg:
                side = "+" if stable_uniform(self.seed, "tie", req.item_id) < 0.5 else "-"
                return polar[side], 0.5, f"lexicon tie ({pos}:{neg}), guessed"
            side = "+" if pos > neg else "-"
            conf = 0.5 + 0.5 * abs(pos - neg) / (pos + neg)
            return polar[side], conf, f"lexicon {pos} positive vs {neg} negative cues"
        if req.reference is None:
            return None, 0.5, "no reference and no lexicon for these labels"
        wrong = stable_uniform(self.seed, "err", req.item_id) < self.error_rate
        if wrong:
            others = [lab for lab in req.labels if norm_label(lab) != norm_label(req.reference)]
            if others:
                pick = others[int(stable_uniform(self.seed, "pick", req.item_id) * len(others))]
                return pick, 0.6, "reference-guided (simulated judge error)"
        return req.reference, 0.9, "reference-guided"

    def judge(self, req: JudgeRequest) -> JudgeVerdict:
        believed, conf, why = self._believed(req)
        if req.options:
            if stable_uniform(self.seed, "position", req.item_id) < self.position_bias:
                return JudgeVerdict(None, conf, 0, "position-biased: chose the first option")
            for i, opt in enumerate(req.options):
                if believed is not None and extract_label(opt, req.labels) == believed:
                    return JudgeVerdict(None, conf, i, why)
            return JudgeVerdict(None, 0.5, 0, "no option matched; defaulted to first")
        said = extract_label(req.candidate, req.labels)
        passed = believed is not None and said == believed
        if (
            not passed
            and self.verbosity_bias
            and len(req.candidate or "") > 40
            and stable_uniform(self.seed, "verbose", req.item_id) < self.verbosity_bias
        ):
            return JudgeVerdict(True, 0.7, None, "verbosity-biased: long answer accepted")
        return JudgeVerdict(passed, conf if passed else 1 - conf, None, why)


def load_judge(spec: str = "stub", params: dict[str, Any] | None = None) -> Judge:
    params = dict(params or {})
    if spec == "stub":
        return StubJudge(**params)
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"judge spec {spec!r} must be 'stub' or 'package.module:ClassName'")
    judge = getattr(importlib.import_module(module_name), attr)(**params)
    if not isinstance(judge, Judge):
        raise TypeError(f"{spec} does not implement name + judge(request) -> JudgeVerdict")
    return judge
