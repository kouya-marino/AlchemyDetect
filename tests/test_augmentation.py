"""Tests for the changed copies of training images."""

import json
import random

import cv2
import numpy as np
import pytest

from alchemydetect.core.augmentation import (
    AugmentSettings,
    add_changed_copies,
    change_annotation,
    change_pixels,
    pick_changes,
)

WIDTH, HEIGHT, BOX = 60, 40, [40, 5, 15, 10]


def _ann(**extra):
    x, y, w, h = BOX
    corners = [[x, y, x + w, y, x + w, y + h, x, y + h]]
    return {
        "id": 1,
        "image_id": 3,
        "category_id": 1,
        "bbox": BOX,
        "area": 150,
        "iscrowd": 0,
        "segmentation": corners,
        **extra,
    }


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_labels_move_with_the_pixels(turns, mirrored):
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[5:15, 40:55] = 255
    changed = change_pixels(image, turns, mirrored, 1, 0)
    assert changed.shape[:2] == ((HEIGHT, WIDTH) if turns % 2 == 0 else (WIDTH, HEIGHT))
    ys, xs = np.nonzero(changed[:, :, 0])
    seen = [xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()]
    ann = change_annotation(_ann(), WIDTH, HEIGHT, turns, mirrored)
    assert ann["bbox"] == seen
    outline = ann["segmentation"][0]
    assert [min(outline[::2]), min(outline[1::2])] == seen[:2]
    assert [max(outline[::2]) - min(outline[::2]), max(outline[1::2]) - min(outline[1::2])] == seen[2:]


def test_masks_that_are_not_polygons():
    rle = {"size": [HEIGHT, WIDTH], "counts": "x"}
    with pytest.raises(ValueError, match="RLE"):
        change_annotation(_ann(segmentation=rle), WIDTH, HEIGHT, 1, False)
    region = change_annotation(_ann(segmentation=rle, iscrowd=1), WIDTH, HEIGHT, 1, False)
    assert "segmentation" not in region and region["iscrowd"] == 1


def test_light():
    gray = np.full((4, 4, 3), 128, np.uint8)
    assert change_pixels(gray, 0, False, 1.5, 0).mean() == 128  # contrast keeps the middle
    assert change_pixels(gray, 0, False, 1, 40).mean() == 168
    assert change_pixels(gray, 0, False, 1, 500).max() == 255


def test_only_allowed_changes_are_picked():
    rng = random.Random(0)
    picks = [pick_changes(AugmentSettings(quarter_turns=True), rng) for _ in range(200)]
    assert {(turns, mirrored) for turns, mirrored, *_ in picks} == {(1, False), (2, False), (3, False)}
    assert all(pick[2:] == (1, 0) for pick in picks)
    picks = [pick_changes(AugmentSettings(upside_down=True, light=0.2), rng) for _ in range(200)]
    assert {(turns, mirrored) for turns, mirrored, *_ in picks} == {(0, False), (0, True)}
    assert all(0.8 <= contrast <= 1.2 and abs(brightness) <= 25.5 for _, _, contrast, brightness in picks)
    assert not AugmentSettings(copies=3).changes_something()


def test_add_changed_copies(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    coco = {
        "images": [
            {"id": i, "file_name": f"{n}.png", "width": WIDTH, "height": HEIGHT} for i, n in ((3, "a"), (8, "b"))
        ],
        "annotations": [_ann(), _ann(id=2)],
        "categories": [{"id": 1, "name": "cat"}],
    }
    source = tmp_path / "train.json"
    source.write_text(json.dumps(coco))
    settings = AugmentSettings(copies=2, quarter_turns=True, light=0.1)
    path = add_changed_copies(str(source), str(tmp_path), tmp_path / "copies", settings, log_fn=lambda msg: None)
    result = json.loads(open(path).read())
    assert len(result["images"]) == 6 and result["categories"] == coco["categories"]
    assert len({ann["id"] for ann in result["annotations"]}) == 6  # two objects in "a" and its two copies
    for img in result["images"]:
        assert cv2.imread(img["file_name"]).shape[:2] == (img["height"], img["width"])
    assert json.loads(source.read_text()) == coco
    again = add_changed_copies(str(source), str(tmp_path), tmp_path / "again", settings, log_fn=lambda msg: None)
    assert json.loads(open(again).read())["annotations"] == result["annotations"]  # repeatable
    assert add_changed_copies(str(source), str(tmp_path), tmp_path / "x", settings, should_stop=lambda: True) is None
