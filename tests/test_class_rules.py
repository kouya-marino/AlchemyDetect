"""Tests for training on other classes than the labelled ones."""

import copy

import pytest

from alchemydetect.core.class_rules import (
    ClassRule,
    apply_rules,
    class_groups,
    count_labels,
    default_rules,
    ng_class_names,
)


def _coco():
    return {
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in (1, 2, 3)],
        "categories": [
            {"id": 9, "name": "bird"},
            {"id": 4, "name": "cat", "supercategory": "pet"},
            {"id": 5, "name": "dog", "supercategory": "pet"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 4, "bbox": [0, 0, 1, 1]},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [0, 0, 2, 2]},
            {"id": 3, "image_id": 2, "category_id": 9, "bbox": [0, 0, 3, 3]},
            {"id": 4, "image_id": 3, "category_id": 9, "bbox": [0, 0, 4, 4], "iscrowd": 1},
        ],
    }


def test_defaults_groups_and_counts():
    coco = _coco()
    rules = default_rules(coco)
    assert list(rules) == ["cat", "dog", "bird"]
    assert apply_rules(coco, rules) is coco
    assert class_groups(coco) == {"bird": "bird", "cat": "pet", "dog": "pet"}
    assert count_labels(coco) == {"cat": 1, "dog": 1, "bird": 1}
    assert ng_class_names(rules) is None


def test_join_and_leave_out():
    coco = _coco()
    before = copy.deepcopy(coco)
    rules = {"cat": ClassRule("pet", True), "dog": ClassRule("pet", True), "bird": ClassRule("")}
    joined = apply_rules(coco, rules)
    assert joined["categories"] == [{"id": 1, "name": "pet"}]
    # The bird is gone, but the ignore region still has to be ignored.
    assert [(a["id"], a["category_id"]) for a in joined["annotations"]] == [(1, 1), (2, 1), (4, 1)]
    assert joined["images"] == coco["images"]
    assert ng_class_names(rules) == ["pet"]
    assert coco == before


@pytest.mark.parametrize(
    "rules, message",
    [
        ({"cat": ClassRule(""), "dog": ClassRule(""), "bird": ClassRule("")}, "At least one"),
        ({"cat": ClassRule("x", True), "dog": ClassRule("x", False), "bird": ClassRule("bird")}, "either NG or OK"),
        ({"cat": ClassRule("cat")}, "dog"),
    ],
)
def test_bad_rules(rules, message):
    with pytest.raises(ValueError, match=message):
        apply_rules(_coco(), rules)
