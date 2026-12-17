"""Tests for choosing the images used for training."""

import copy

import pytest

from alchemydetect.core.dataset_filter import count_objects_without_mask, select_usable_images


def _coco(images):
    """Build a COCO dict from (status, annotations) pairs; image ids start at 1."""
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "cat"}]}
    for i, (status, annotations) in enumerate(images, start=1):
        image = {"id": i, "file_name": f"{i}.jpg"}
        if status:
            image["alchemyannotate_status"] = status
        coco["images"].append(image)
        for extra in annotations:
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": i, "category_id": 1, **extra})
    return coco


BOX = {"bbox": [0, 0, 5, 5]}
IGNORE = {"bbox": [0, 0, 5, 5], "iscrowd": 1, "alchemyannotate_ignore": True}


def _ids(coco):
    return [img["id"] for img in coco["images"]]


def test_status_decides_which_images_are_used():
    coco = _coco([("has_boxes", [BOX]), ("clean", []), ("draft", [BOX]), ("todo", []), ("clean", [IGNORE])])
    before = copy.deepcopy(coco)
    for use_unannotated in (False, True):
        selected, notes = select_usable_images(coco, use_unannotated)
        assert _ids(selected) == [1, 2, 5]
        assert {a["image_id"] for a in selected["annotations"]} == {1, 5}
        assert notes == [
            "Left out 2 images not finished in the annotation tool",
            "Using 2 images without objects as clean examples",
        ]
    assert coco == before


@pytest.mark.parametrize("use_unannotated, expected", [(False, [1]), (True, [1, 2, 3])])
def test_files_without_status_follow_the_option(use_unannotated, expected):
    selected, notes = select_usable_images(_coco([(None, [BOX]), (None, []), (None, [IGNORE])]), use_unannotated)
    assert _ids(selected) == expected
    assert len(notes) == 1


def test_nothing_to_report():
    coco = _coco([(None, [BOX])])
    assert select_usable_images(coco) == (coco, [])


def test_count_objects_without_mask():
    polygon = {"segmentation": [[0, 0, 5, 0, 5, 5]]}
    coco = _coco([(None, [BOX, {**BOX, **polygon}, {**BOX, "segmentation": []}, IGNORE])])
    assert count_objects_without_mask(coco) == 2
