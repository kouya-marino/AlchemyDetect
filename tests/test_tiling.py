"""Tests for cutting images into tiles and merging the detections."""

import json
import os

import cv2
import numpy as np
import pytest
import torch
from detectron2.structures import Boxes, Instances

from alchemydetect.core.tiling import (
    TileSettings,
    cut_annotations,
    cut_dataset,
    detect_on_tiles,
    merge_detections,
    read_tiling,
    tile_windows,
    write_model_info,
)


@pytest.mark.parametrize("width, height", [(1000, 700), (401, 400), (400, 3000), (4032, 3024)])
def test_windows_cover_the_image_with_overlap(width, height):
    settings = TileSettings(size=400, overlap=0.25)
    windows = tile_windows(width, height, settings)
    covered = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in windows:
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert x2 - x1 == min(400, width) and y2 - y1 == min(400, height)
        covered[y1:y2, x1:x2] = True
    assert covered.all()
    starts = sorted({w[0] for w in windows})
    assert all(b - a <= 300 for a, b in zip(starts, starts[1:]))


def test_small_image_is_not_cut():
    assert tile_windows(400, 300, TileSettings(size=400)) == []


def _ann(bbox, **extra):
    return {"id": 1, "image_id": 1, "category_id": 1, "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0, **extra}


def test_cut_annotations():
    window = (100, 100, 200, 200)
    inside = _ann([110, 120, 20, 30])
    half = _ann([190, 150, 20, 20])
    sliver = _ann([195, 150, 50, 10])
    outside = _ann([300, 300, 10, 10])
    larger_than_tile = _ann([0, 0, 1000, 1000])
    cut = cut_annotations([inside, half, sliver, outside, larger_than_tile], window)
    assert [ann["bbox"] for ann in cut] == [[10, 20, 20, 30], [90, 50, 10, 20], [0, 0, 100, 100]]
    assert inside["bbox"] == [110, 120, 20, 30]  # input untouched


def test_cut_annotations_clips_masks():
    square = _ann([50, 120, 100, 20], segmentation=[[50, 120, 150, 120, 150, 140, 50, 140]])
    (cut,) = cut_annotations([square], (100, 100, 200, 200))
    xs, ys = cut["segmentation"][0][::2], cut["segmentation"][0][1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (0, 50, 20, 40)
    with pytest.raises(ValueError, match="RLE"):
        cut_annotations([{**square, "segmentation": {"size": [1, 1], "counts": "x"}}], (100, 100, 200, 200))


def _dataset(temp_dir, size=(300, 200)):
    rng = np.random.default_rng(0)
    image = cv2.resize(rng.integers(0, 255, (6, 8, 3), dtype=np.uint8), size, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(temp_dir, "a.jpg"), image)
    coco = {
        "images": [{"id": 5, "file_name": "a.jpg", "width": size[0], "height": size[1]}],
        "annotations": [{**_ann([x, 10, 30, 30]), "id": i, "image_id": 5} for i, x in enumerate((10, 50, 100, 250))],
        "categories": [{"id": 1, "name": "cat"}],
    }
    path = os.path.join(temp_dir, "a.json")
    with open(path, "w") as f:
        json.dump(coco, f)
    return path, cv2.imread(os.path.join(temp_dir, "a.jpg"))


@pytest.mark.parametrize("whole_image", [True, False])
def test_cut_dataset(temp_dir, whole_image):
    json_path, image = _dataset(temp_dir)
    settings = TileSettings(size=150, overlap=0.2, whole_image=whole_image)
    out = os.path.join(temp_dir, "tiles")
    tiles_json = cut_dataset(json_path, temp_dir, out, settings, log_fn=lambda msg: None)
    with open(tiles_json) as f:
        tiles = json.load(f)
    windows = tile_windows(300, 200, settings)
    assert len(tiles["images"]) == len(windows) + whole_image
    assert len({ann["id"] for ann in tiles["annotations"]}) == len(tiles["annotations"])
    for img, (x1, y1, x2, y2) in zip(tiles["images"][whole_image:], windows):
        pixels = cv2.imread(img["file_name"])
        assert pixels.shape[:2] == (img["height"], img["width"])
        assert np.abs(pixels.astype(int) - image[y1:y2, x1:x2]).mean() < 5
    assert cut_dataset(json_path, temp_dir, out, settings, should_stop=lambda: True) is None


def test_cut_dataset_rejects_wrong_size(temp_dir):
    json_path, _ = _dataset(temp_dir)
    with open(json_path) as f:
        coco = json.load(f)
    coco["images"][0].update(width=200, height=300)
    with open(json_path, "w") as f:
        json.dump(coco, f)
    with pytest.raises(ValueError, match="differs"):
        cut_dataset(json_path, temp_dir, os.path.join(temp_dir, "t"), TileSettings(size=150))


WHOLE, LEFT, RIGHT = (0, 0, 200, 100), (0, 0, 120, 100), (80, 0, 200, 100)


def _merge(*detections):
    """Merge (box, score, class, window) tuples from a 200 x 100 image."""
    boxes, scores, classes, windows = zip(*detections)
    merged, groups = merge_detections(boxes, scores, classes, windows, (200, 100))
    return merged.tolist(), groups


def test_merge_keeps_the_best_of_duplicates():
    boxes, groups = _merge(([85, 20, 110, 50], 0.6, 0, LEFT), ([86, 21, 110, 50], 0.9, 0, RIGHT))
    assert boxes == [[86, 21, 110, 50]] and groups == [[1, 0]]


def test_merge_prefers_the_complete_box():
    # The right tile shows most of the object and is more certain, but its box is cut off at x = 80.
    boxes, groups = _merge(([80, 10, 160, 90], 0.95, 0, RIGHT), ([50, 10, 160, 90], 0.7, 0, WHOLE))
    assert boxes == [[50, 10, 160, 90]] and groups == [[0, 1]]


def test_merge_joins_parts_when_no_tile_shows_the_whole_object():
    boxes, groups = _merge(([20, 10, 120, 90], 0.8, 0, LEFT), ([80, 12, 190, 88], 0.9, 0, RIGHT))
    assert boxes == [[20, 10, 190, 90]] and groups == [[1, 0]]


def test_merge_follows_an_object_over_several_tiles():
    tiles = [(0, 0, 80, 100), (60, 0, 140, 100), (120, 0, 200, 100)]
    boxes, _ = _merge(*(([max(10, t[0]), 10, min(190, t[2]), 90], 0.9 - i / 10, 0, t) for i, t in enumerate(tiles)))
    assert boxes == [[10, 10, 190, 90]]


def test_merge_keeps_a_small_object_inside_a_large_one():
    boxes, _ = _merge(([90, 40, 110, 60], 0.9, 0, RIGHT), ([5, 5, 195, 95], 0.1, 0, WHOLE))
    assert boxes == [[90, 40, 110, 60], [5, 5, 195, 95]]


def test_merge_keeps_other_classes_and_neighbours():
    boxes, _ = _merge(
        ([85, 10, 95, 20], 0.9, 0, LEFT), ([85, 10, 95, 20], 0.8, 1, RIGHT), ([94, 10, 104, 20], 0.7, 0, RIGHT)
    )
    assert len(boxes) == 3


def test_image_border_does_not_count_as_cut_off():
    boxes, _ = _merge(([0, 0, 40, 100], 0.9, 0, LEFT), ([0, 0, 60, 100], 0.8, 0, WHOLE))
    assert boxes == [[0, 0, 40, 100]]


def test_merge_nothing():
    boxes, groups = merge_detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0), [], (10, 10))
    assert boxes.shape == (0, 4) and groups == []


def _detect_bright(with_masks):
    """Fake model: one detection around all bright pixels."""

    def detect(image):
        bright = image[:, :, 0] > 128
        instances = Instances(image.shape[:2])
        ys, xs = np.nonzero(bright)
        found = len(xs) > 0
        box = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]] if found else np.zeros((0, 4))
        instances.pred_boxes = Boxes(torch.tensor(np.array(box), dtype=torch.float32))
        instances.scores = torch.full((int(found),), 0.9)
        instances.pred_classes = torch.zeros(int(found), dtype=torch.int64)
        if with_masks:
            instances.pred_masks = torch.from_numpy(bright[None] if found else bright[None][:0])
        return instances

    return detect


@pytest.mark.parametrize("with_masks", [True, False])
@pytest.mark.parametrize("box", [(130, 20, 160, 50), (10, 10, 290, 190)])
def test_detect_on_tiles_returns_whole_image_coordinates(with_masks, box):
    x1, y1, x2, y2 = box
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[y1:y2, x1:x2] = 255
    result = detect_on_tiles(_detect_bright(with_masks), image, TileSettings(size=150, overlap=0.3))
    assert result.image_size == (200, 300)
    assert result.pred_boxes.tensor.tolist() == [list(box)]
    if with_masks:
        assert np.array_equal(result.pred_masks[0].numpy(), image[:, :, 0] > 0)


def test_detect_on_tiles_without_detections():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    assert len(detect_on_tiles(_detect_bright(True), image, TileSettings(size=150))) == 0


def test_model_info_round_trip(temp_dir):
    assert read_tiling(temp_dir) is None  # models trained before tiles existed
    write_model_info(temp_dir, TileSettings(size=1024, overlap=0.1, whole_image=False))
    assert read_tiling(temp_dir) == TileSettings(size=1024, overlap=0.1, whole_image=False)
    write_model_info(temp_dir)
    assert read_tiling(temp_dir) is None
