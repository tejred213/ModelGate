"""Load runs and complete their results from evaluation evidence.

A run.json from Forge has ``results: []`` and ``evaluation_status: pending``. Gate completes
it from, in order of preference:

1. results already present in run.json (e.g. a hand-written or pre-evaluated run);
2. ``graded.json`` next to run.json (or ``run.evidence_ref``) - Probe's grading output, which
   also carries per-example verdicts, so relative rules can use paired bootstrap deltas;
3. a ``--sensitivity`` report from Lens that lists the run among its candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..artifacts import EvalPack, GradedReport, Run, SensitivityReport, TaskResult, TaskSpec
from ..common.evaldata import build_task_data
from ..common.io import read_json, relref, resolve_ref
from ..common.metrics import EvalData


@dataclass
class LoadedRun:
    path: Path
    run: Run
    evidence: str | None = None
    filled: bool = False
    graded_path: Path | None = None
    _graded: GradedReport | None = field(default=None, repr=False)
    _evalpack: EvalPack | None = field(default=None, repr=False)
    _data: dict[str, EvalData | None] = field(default_factory=dict, repr=False)

    @property
    def run_id(self) -> str:
        return self.run.run_id

    def result(self, task_id: str) -> TaskResult | None:
        return next((r for r in self.run.results if r.task_id == task_id), None)

    def graded(self) -> GradedReport | None:
        if self._graded is None and self.graded_path is not None and self.graded_path.exists():
            self._graded = GradedReport.model_validate(read_json(self.graded_path))
        return self._graded

    def evalpack(self) -> EvalPack | None:
        if self._evalpack is None:
            candidates = []
            graded = self.graded()
            if graded is not None and self.graded_path is not None:
                candidates.append(resolve_ref(graded.evalpack_ref, self.graded_path.parent))
            if self.run.evalpack_ref:
                candidates.append(resolve_ref(self.run.evalpack_ref, self.path.parent))
            for cand in candidates:
                if cand.exists():
                    self._evalpack = EvalPack.model_validate(read_json(cand))
                    break
        return self._evalpack

    def evalpack_path(self) -> Path | None:
        if self.run.evalpack_ref:
            p = resolve_ref(self.run.evalpack_ref, self.path.parent)
            return p if p.exists() else None
        return None

    def task_data(self, task_id: str) -> EvalData | None:
        """Per-example data for one task (from graded.json), for paired statistics."""
        if task_id in self._data:
            return self._data[task_id]
        data = None
        graded = self.graded()
        if graded is not None:
            examples = sorted(
                (e for e in graded.examples if e.task_id == task_id), key=lambda e: e.id
            )
            if examples:
                pack = self.evalpack()
                spec = next((t for t in pack.tasks if t.id == task_id), None) if pack else None
                spec = spec or TaskSpec(id=task_id)
                golds = [(e.id, e.label, e.stratum) for e in examples]
                preds = {e.id: {"prediction": e.prediction, "scores": e.scores} for e in examples}
                judge = {e.id: bool(e.judge_pass) for e in examples}
                try:
                    data, _ = build_task_data(spec, golds, preds, judge=judge)
                except ValueError:
                    data = None
        self._data[task_id] = data
        return data


def load_run(path: str | Path, sensitivity: SensitivityReport | None = None) -> LoadedRun:
    path = Path(path)
    run = Run.model_validate(read_json(path))
    loaded = LoadedRun(path=path, run=run)
    run_dir = path.parent
    graded_path = run_dir / (run.evidence_ref or "graded.json")
    if run.results:
        loaded.evidence = "run.json"
        refs = {r.examples_ref for r in run.results if r.examples_ref}
        if refs:
            loaded.graded_path = resolve_ref(sorted(refs)[0], run_dir)
        return loaded
    if graded_path.exists():
        graded = GradedReport.model_validate(read_json(graded_path))
        ref = relref(graded_path, run_dir)
        run.results = [r.model_copy(update={"examples_ref": ref}) for r in graded.results]
        run.evaluation_status = "complete"
        run.evidence_ref = ref
        if not run.evalpack_ref:
            pack = resolve_ref(graded.evalpack_ref, graded_path.parent)
            run.evalpack_ref = relref(pack, run_dir)
        loaded.evidence, loaded.filled, loaded.graded_path = ref, True, graded_path
        loaded._graded = graded
        return loaded
    if sensitivity is not None:
        cand = next((c for c in sensitivity.candidates if c.run_id == run.run_id), None)
        if cand is not None:
            run.results = list(cand.results)
            run.evaluation_status = "complete"
            loaded.evidence, loaded.filled = "sensitivity.json", True
    return loaded
