"""Words for the detected subject, used in labels, overlays and the report."""

from __future__ import annotations

from dataclasses import dataclass

IRREGULAR_PLURALS = {"person": "people", "sheep": "sheep", "mouse": "mice", "bus": "buses"}


@dataclass(frozen=True)
class Subject:
    singular: str
    plural: str

    @classmethod
    def from_class_name(cls, name: str) -> Subject:
        """``person`` gives ``people``. Every other COCO name takes an ``s``."""
        return cls(name, IRREGULAR_PLURALS.get(name, f"{name}s"))

    @property
    def title(self) -> str:
        """Capitalised singular for identity labels, such as ``Cat`` in ``Cat 3``."""
        return self.singular[:1].upper() + self.singular[1:]

    def count(self, value: int) -> str:
        return f"{value} {self.singular if value == 1 else self.plural}"
