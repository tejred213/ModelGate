"""Signing release decisions.

The signed payload is the canonical JSON (sorted keys, compact) of the decision without its
``signature`` field. With ``MODELGATE_SIGNING_KEY`` set the signature is an HMAC-SHA256
(authenticity: only key holders can produce it); without it, a SHA-256 digest
(integrity only: detects edits, not forgery). The HTML report is a pure function of the
decision, so verifying a report also re-renders it and compares bytes - editing the visible
page without the embedded decision is caught too.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from pathlib import Path

from ..artifacts import GateDecision, Signature
from ..common.io import canonical_dumps, read_json, sha256_text

KEY_ENV = "MODELGATE_SIGNING_KEY"
_EMBED = re.compile(
    r'<script type="application/json" id="modelgate-decision">(.*?)</script>', re.DOTALL
)
_FORMAT = re.compile(r'<meta name="modelgate-report-format" content="(\d+)">')


def payload(decision: GateDecision) -> bytes:
    data = decision.model_dump(mode="json")
    data.pop("signature", None)
    return canonical_dumps(data).encode("utf-8")


def sign(decision: GateDecision, key: str | None = None) -> Signature:
    key = key if key is not None else os.environ.get(KEY_ENV)
    data = payload(decision)
    if key:
        mac = hmac.new(key.encode("utf-8"), data, hashlib.sha256).hexdigest()
        return Signature(alg="hmac-sha256", value=mac, key_id=sha256_text(key)[:12])
    return Signature(alg="sha256", value=hashlib.sha256(data).hexdigest())


def embed(json_text: str) -> str:
    """JSON safe to place inside a <script> element."""
    return json_text.replace("</", "<\\/")


def extract(html_text: str) -> str:
    match = _EMBED.search(html_text)
    if match is None:
        raise ValueError("no embedded modelgate decision found in this HTML file")
    return match.group(1).replace("<\\/", "</")


def report_format(html_text: str) -> int:
    """The report format a page was rendered in (pages from before the stamp are format 1)."""
    match = _FORMAT.search(html_text)
    return int(match.group(1)) if match else 1


def load_decision(path: str | Path) -> tuple[GateDecision, str | None]:
    """The decision in a release.json, or the one embedded in a release.html (plus its text)."""
    path = Path(path)
    if path.suffix.lower() in {".html", ".htm"}:
        text = path.read_text(encoding="utf-8")
        return GateDecision.model_validate(json.loads(extract(text))), text
    return GateDecision.model_validate(read_json(path)), None


def verify(path: str | Path, key: str | None = None) -> tuple[bool, list[str]]:
    """Check a release.json or release.html. Returns (ok, human-readable findings)."""
    from .report import REPORT_FORMAT, render_html  # local: report imports this module

    path = Path(path)
    decision, html = load_decision(path)
    sig = decision.signature
    notes: list[str] = []
    if sig is None:
        return False, ["decision carries no signature"]
    key = key if key is not None else os.environ.get(KEY_ENV)
    ok = True
    if sig.alg == "hmac-sha256":
        if not key:
            return False, [f"signed with HMAC key {sig.key_id}; set {KEY_ENV} to verify"]
        if sha256_text(key)[:12] != sig.key_id:
            ok = False
            notes.append(f"key id mismatch: report was signed with key {sig.key_id}")
        expected = sign(decision, key).value
        if hmac.compare_digest(expected, sig.value):
            notes.append(f"HMAC-SHA256 signature valid (key {sig.key_id})")
        else:
            ok = False
            notes.append("HMAC-SHA256 signature INVALID: the decision was modified")
    else:
        expected = hashlib.sha256(payload(decision)).hexdigest()
        if hmac.compare_digest(expected, sig.value):
            notes.append(f"SHA-256 digest valid (integrity only; set {KEY_ENV} to sign)")
        else:
            ok = False
            notes.append("SHA-256 digest INVALID: the decision was modified")
    if html is not None:
        found = report_format(html)
        if found != REPORT_FORMAT:
            ok = False
            notes.append(
                f"this page uses report format {found}, from a different ModelGate version "
                f"(this one writes format {REPORT_FORMAT}), so its body cannot be re-checked; "
                f"re-render it from the signed decision with `modelgate gate render {path.name}`"
            )
        elif render_html(decision) == html:
            notes.append("report body matches the signed decision byte-for-byte")
        else:
            ok = False
            notes.append("report body was modified after signing (does not re-render identically)")
    return ok, notes
