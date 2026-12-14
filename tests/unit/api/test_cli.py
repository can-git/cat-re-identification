from __future__ import annotations

from cat_reid.api.cli import parse_classes


def test_classes_are_split_and_normalised_to_coco_names() -> None:
    assert parse_classes("Teddy-Bear, cat") == ("teddy bear", "cat")
    assert parse_classes("person") == ("person",)
    assert parse_classes(" , ") == ()
