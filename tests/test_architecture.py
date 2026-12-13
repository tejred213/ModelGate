"""Structural guarantees: modules compose only through artifacts, never through internals."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from conftest import ROOT, cli

PKG = ROOT / "modelgate"
MODULES = ["curator", "probe", "lens", "forge", "gate"]
SHARED = {"artifacts", "common"}


def _imported_subpackages(path: Path, own: str) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    depth_to_pkg = len(path.relative_to(PKG).parts) - 1  # dirs below modelgate/
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "modelgate" and len(parts) > 1:
                    found.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")
            if node.level == 0 and mod[0] == "modelgate" and len(mod) > 1:
                found.add(mod[1])
            elif node.level > depth_to_pkg:  # climbs up to modelgate/
                if mod[0]:
                    found.add(mod[0])
                else:
                    found.update(a.name for a in node.names)
            elif node.level >= 1:
                found.add(own)
    return found


@pytest.mark.parametrize("module", [m for m in MODULES if (PKG / m / "__init__.py").exists()])
def test_module_imports_only_itself_and_shared_kernel(module):
    for path in sorted((PKG / module).rglob("*.py")):
        used = _imported_subpackages(path, module)
        foreign = used - SHARED - {module}
        assert not foreign, f"{path.relative_to(ROOT)} imports other modules: {sorted(foreign)}"


def test_shared_kernel_imports_no_module():
    for pkg in SHARED:
        for path in sorted((PKG / pkg).rglob("*.py")):
            used = _imported_subpackages(path, pkg)
            assert not (used & set(MODULES)), f"{path.relative_to(ROOT)} imports a module"


@pytest.mark.parametrize("module", [m for m in MODULES if (PKG / m / "__init__.py").exists()])
def test_every_module_has_readme_with_elevator_pitch(module):
    readme = (PKG / module / "README.md").read_text()
    assert "## Elevator pitch" in readme
    assert "modelgate" in readme  # shows CLI usage


def test_schema_export(tmp_path):
    cli("schema", "export", "--out", tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert "run.schema.json" in names and "dataset.schema.json" in names
