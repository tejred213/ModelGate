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
import os
import re
from pathlib import Path

from ..artifacts import GateDecision, Signature
from ..common.io import canonical_dumps, read_json, sha256_text

KEY_ENV = "MODELGATE_SIGNING_KEY"
_EMBED = re.compile(
    r'<script type="application/json" id="modelgate-decision">(.*?)</script>', re.DOTALL
)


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


def verify(path: str | Path, key: str | None = None) -> tuple[bool, list[str]]:
    """Check a release.json or release.html. Returns (ok, human-readable findings)."""
    from .report import render_html  # local import: report imports nothing from here

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    is_html = path.suffix.lower() in {".html", ".htm"}
    import json

    raw = json.loads(extract(text)) if is_html else read_json(path)
    decision = GateDecision.model_validate(raw)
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
    if is_html:
        if render_html(decision) == text:
            notes.append("report body matches the signed decision byte-for-byte")
        else:
            ok = False
            notes.append("report body was modified after signing (does not re-render identically)")
    return ok, notes
