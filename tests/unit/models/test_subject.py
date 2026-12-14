from __future__ import annotations

from cat_reid.models.subject import Subject


def test_regular_and_irregular_plurals() -> None:
    assert Subject.from_class_name("cat").plural == "cats"
    assert Subject.from_class_name("person").plural == "people"
    assert Subject.from_class_name("teddy bear").title == "Teddy bear"


def test_count_uses_singular_for_one() -> None:
    person = Subject.from_class_name("person")

    assert person.count(1) == "1 person"
    assert person.count(3) == "3 people"
