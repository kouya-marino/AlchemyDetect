"""Tests for the image-level train/validation split."""

import json
import os

import pytest

from alchemydetect.core.dataset_split import (
    exclude_images,
    make_folds,
    parse_exclude_list,
    split_coco,
    write_split,
)


def _coco(classes_per_image):
    """Build a COCO dict; image i gets one annotation per listed class id."""
    images, annotations = [], []
    for i, classes in enumerate(classes_per_image, start=1):
        images.append({"id": i, "file_name": f"sub/img_{i}.jpg", "width": 10, "height": 10})
        for cls in classes:
            annotations.append({"id": len(annotations) + 1, "image_id": i, "category_id": cls, "bbox": [0, 0, 5, 5]})
    return {
        "info": {"description": "synthetic"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c, "name": f"class_{c}"} for c in (1, 2, 3)],
    }


def test_folds_cover_every_image_once():
    coco = _coco([[1]] * 11 + [[]] * 6)
    folds = make_folds(coco, 5)
    assert sorted(i for fold in folds for i in fold) == list(range(1, 18))
    assert max(map(len, folds)) - min(map(len, folds)) <= 2


def test_rare_class_and_empty_images_are_spread():
    coco = _coco([[1]] * 20 + [[1, 2]] * 5 + [[]] * 10)
    for fold in make_folds(coco, 5, seed=3):
        assert sum(1 for i in fold if 21 <= i <= 25) == 1  # rare class 2
        assert sum(1 for i in fold if i > 25) == 2  # images without annotations


def test_folds_are_reproducible_and_seeded():
    coco = _coco([[1], [2], [3], [], [1, 2]] * 6)
    assert make_folds(coco, 3, seed=1) == make_folds(coco, 3, seed=1)
    assert make_folds(coco, 3, seed=1) != make_folds(coco, 3, seed=2)


@pytest.mark.parametrize("num_folds", [1, 4])
def test_invalid_fold_count(num_folds):
    with pytest.raises(ValueError):
        make_folds(_coco([[1]] * 3), num_folds)


def test_split_keeps_annotations_with_their_image():
    coco = _coco([[1, 1], [2], [], [3]])
    train, val = split_coco(coco, {1, 3})
    assert {i["id"] for i in val["images"]} == {1, 3}
    assert {a["image_id"] for a in val["annotations"]} == {1}
    assert {a["image_id"] for a in train["annotations"]} == {2, 4}
    # Both sides need every category, or class ids would shift between them.
    assert train["categories"] == val["categories"] == coco["categories"]
    assert len(coco["images"]) == 4  # input untouched


def test_exclude_by_path_or_name():
    coco = exclude_images(_coco([[1], [2], [3]]), {"img_1.jpg", "sub/img_3.jpg"})
    assert [i["id"] for i in coco["images"]] == [2]
    assert [a["image_id"] for a in coco["annotations"]] == [2]


def test_exclude_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="typo.jpg"):
        exclude_images(_coco([[1]]), {"typo.jpg"})


def test_parse_exclude_list():
    assert parse_exclude_list("# reason\na.jpg\n\n  b c.jpg  \n") == {"a.jpg", "b c.jpg"}


def test_write_split(temp_dir):
    source = os.path.join(temp_dir, "all.json")
    with open(source, "w") as f:
        json.dump(_coco([[1], [2], [3], [], [1], [2]]), f)
    out = os.path.join(temp_dir, "out")
    train_path, val_path = write_split(source, out, num_folds=2, fold=1, exclude={"img_6.jpg"})
    with open(train_path) as f:
        train = {i["id"] for i in json.load(f)["images"]}
    with open(val_path) as f:
        val = {i["id"] for i in json.load(f)["images"]}
    assert not train & val
    assert train | val == {1, 2, 3, 4, 5}


def test_write_split_rejects_bad_fold(temp_dir):
    with pytest.raises(ValueError, match="Fold"):
        write_split("unused.json", temp_dir, num_folds=3, fold=3)
