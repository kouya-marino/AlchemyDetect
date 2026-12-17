"""Tests for the image-level train/validation split."""

import json
import os

import pytest

from alchemydetect.core.dataset_split import (
    exclude_images,
    make_folds,
    parse_exclude_list,
    prepare_training_data,
    split_coco,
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


def _write(temp_dir, name, coco):
    path = os.path.join(temp_dir, name)
    with open(path, "w") as f:
        json.dump(coco, f)
    return path


def _image_ids(json_path):
    with open(json_path) as f:
        return {i["id"] for i in json.load(f)["images"]}


def test_prepare_without_options_returns_the_original_files(temp_dir):
    out = os.path.join(temp_dir, "out")
    train = _write(temp_dir, "train.json", _coco([[1], [2]]))
    val = _write(temp_dir, "val.json", _coco([[1]]))
    assert prepare_training_data(train, out, val) == (train, val, [])
    assert not os.path.exists(out)


def test_prepare_splits_and_excludes(temp_dir):
    source = _write(temp_dir, "all.json", _coco([[1], [2], [3], [], [1], [2]]))
    with open(source) as f:
        before = f.read()
    out = os.path.join(temp_dir, "out")
    folds = []
    for fold in range(2):
        train, val, _ = prepare_training_data(
            source, out, num_folds=2, fold=fold, exclude={"img_6.jpg"}, use_unannotated=True
        )
        assert not _image_ids(train) & _image_ids(val)
        assert _image_ids(train) | _image_ids(val) == {1, 2, 3, 4, 5}
        folds.append(_image_ids(val))
    assert folds[0] | folds[1] == {1, 2, 3, 4, 5}
    with open(source) as f:
        assert f.read() == before


def test_prepare_excludes_from_separate_validation_file(temp_dir):
    train = _write(temp_dir, "train.json", _coco([[1], [2]]))
    val = _coco([[1], [2], [3]])
    for img in val["images"]:
        img["file_name"] = f"val_{img['id']}.jpg"
    val = _write(temp_dir, "val.json", val)
    out = os.path.join(temp_dir, "out")
    new_train, new_val, _ = prepare_training_data(train, out, val, exclude={"img_2.jpg", "val_3.jpg"})
    assert _image_ids(new_train) == {1}
    assert _image_ids(new_val) == {1, 2}


def test_prepare_without_validation_data(temp_dir):
    source = _write(temp_dir, "all.json", _coco([[1], [2]]))
    train, val, _ = prepare_training_data(source, temp_dir, exclude={"img_1.jpg"})
    assert _image_ids(train) == {2}
    assert val is None


@pytest.mark.parametrize(
    "options, message",
    [
        ({"exclude": {"typo.jpg"}}, "typo.jpg"),
        ({"num_folds": 2, "fold": 2}, "Fold"),
        ({"num_folds": 3}, "Cannot split"),
        ({"exclude": {"img_1.jpg", "img_2.jpg"}}, "No training images"),
    ],
)
def test_prepare_rejects_bad_settings(temp_dir, options, message):
    source = _write(temp_dir, "all.json", _coco([[1], [2]]))
    with pytest.raises(ValueError, match=message):
        prepare_training_data(source, os.path.join(temp_dir, "out"), **options)


def test_prepare_never_overwrites_its_input(temp_dir):
    source = _write(temp_dir, "train_prepared.json", _coco([[1], [2]]))
    with pytest.raises(ValueError, match="output directory"):
        prepare_training_data(source, temp_dir, num_folds=2)
    assert _image_ids(source) == {1, 2}


def test_prepare_filters_before_splitting(temp_dir):
    coco = _coco([[1], [1], [1], [1], [], []])
    coco["images"][3]["alchemyannotate_status"] = "draft"
    coco["images"][4]["alchemyannotate_status"] = "clean"
    source = _write(temp_dir, "all.json", coco)
    train, val, notes = prepare_training_data(source, os.path.join(temp_dir, "out"), num_folds=2)
    assert _image_ids(train) | _image_ids(val) == {1, 2, 3, 5}
    assert len(notes) == 3


def test_ignore_regions_do_not_affect_the_folds():
    coco = _coco([[1]] * 4 + [[]] * 4)
    for i in (5, 6):
        coco["annotations"].append(
            {"id": 90 + i, "image_id": i, "category_id": 2, "iscrowd": 1, "alchemyannotate_ignore": True}
        )
    for fold in make_folds(coco, 4):
        assert len([i for i in fold if i > 4]) == 1


def test_prepare_rejects_different_validation_classes(temp_dir):
    val = _coco([[1]])
    val["categories"][0]["name"] = "other"
    train, val = _write(temp_dir, "train.json", _coco([[1]])), _write(temp_dir, "val.json", val)
    with pytest.raises(ValueError, match="same classes"):
        prepare_training_data(train, temp_dir, val)


def test_prepare_applies_class_rules_after_choosing_images(temp_dir):
    from alchemydetect.core.class_rules import ClassRule

    source = _write(temp_dir, "all.json", _coco([[1], [2], [3], []]))
    rules = {"class_1": ClassRule("a"), "class_2": ClassRule("a"), "class_3": ClassRule("")}
    train, _, _ = prepare_training_data(source, os.path.join(temp_dir, "out"), class_rules=rules)
    with open(train) as f:
        coco = json.load(f)
    assert coco["categories"] == [{"id": 1, "name": "a"}]
    # Image 3 was annotated, so it stays as an image without objects. Image 4 was never annotated.
    assert [i["id"] for i in coco["images"]] == [1, 2, 3]
    assert [(a["image_id"], a["category_id"]) for a in coco["annotations"]] == [(1, 1), (2, 1)]
