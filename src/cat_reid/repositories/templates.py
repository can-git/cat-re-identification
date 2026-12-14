"""Loads report templates shipped inside the package."""

from __future__ import annotations

from importlib.resources import files

TEMPLATE_PACKAGE = "cat_reid.templates"


def load_template(name: str) -> str:
    return files(TEMPLATE_PACKAGE).joinpath(name).read_text(encoding="utf-8")
