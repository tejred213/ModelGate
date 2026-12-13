"""Deterministic artifact IO.

Every artifact is written through ``write_json`` / ``write_jsonl`` so output is
byte-identical for identical input: fixed indentation, insertion-ordered keys built by
deterministic code, trailing newline. The only time-varying value anywhere is
``created_at`` (see ``now_iso``), which honours ``SOURCE_DATE_EPOCH`` for reproducible builds.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def now_iso() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        moment = _dt.datetime.fromtimestamp(int(epoch), tz=_dt.UTC)
    else:
        moment = _dt.datetime.now(tz=_dt.UTC).replace(microsecond=0)
    return moment.isoformat().replace("+00:00", "Z")


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, list | tuple):
        return [to_jsonable(o) for o in obj]
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    return obj


def dumps(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False) + "\n"


def canonical_dumps(obj: Any) -> str:
    """Compact, key-sorted JSON used for hashing and signatures."""
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(obj), encoding="utf-8")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
    return rows


def load_yaml(path: str | Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_model(path: str | Path, cls: type[M]) -> M:
    path = Path(path)
    data = load_yaml(path) if path.suffix in {".yaml", ".yml"} else read_json(path)
    return cls.model_validate(data)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relref(target: str | Path, base_dir: str | Path) -> str:
    """Path of ``target`` relative to ``base_dir`` (posix style), for portable artifact refs."""
    return Path(os.path.relpath(Path(target).resolve(), Path(base_dir).resolve())).as_posix()


def resolve_ref(ref: str, *bases: str | Path) -> Path:
    """Resolve an artifact reference: absolute, else relative to each base, else to the CWD."""
    candidate = Path(ref)
    if candidate.is_absolute():
        return candidate
    for base in bases:
        path = Path(base) / ref
        if path.exists():
            return path
    if candidate.exists():
        return candidate
    return Path(bases[0]) / ref if bases else candidate


def rnd(value: float | None, digits: int = 4) -> float | None:
    if value is None or value != value:  # None or NaN
        return None
    return round(float(value), digits)
