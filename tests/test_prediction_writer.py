"""Tests for saving predictions (synthetic images only)."""

import csv
import json

import cv2
import numpy as np
import pytest
import torch
from detectron2.structures import Boxes, Instances
from PIL import Image

from alchemydetect.core.prediction_writer import (
    EXIF_ORIENTATION_TAG,
    PredictionSaveError,
    box_to_stored,
    build_predictions,
    encode_mask,
    mask_to_stored,
    read_stored_size,
    write_predictions,
)

WIDTH, HEIGHT = 60, 40
BOX = [40, 5, 55, 15]  # x1, y1, x2, y2 of the white area in the stored image


def _save_image(path, orientation=1):
    pixels = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    pixels[BOX[1] : BOX[3], BOX[0] : BOX[2]] = 255
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = orientation
    options = {"lossless": True} if path.suffix == ".webp" else {"quality": 100}
    Image.fromarray(pixels).save(path, exif=exif, **options)
    return str(path)


def _instances(boxes, scores=None, classes=None, size=(HEIGHT, WIDTH), masks=None):
    instances = Instances(size)
    instances.pred_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
    instances.scores = torch.tensor(scores if scores is not None else [0.5] * len(boxes))
    instances.pred_classes = torch.tensor(classes if classes is not None else [0] * len(boxes), dtype=torch.int64)
    if masks is not None:
        instances.pred_masks = torch.from_numpy(np.array(masks, dtype=bool))
    return instances


def _detect_white(path):
    """Box and mask of the white area, in the image as detection sees it."""
    mask = cv2.imread(path)[:, :, 0] > 128
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], mask


def test_coco_structure(tmp_path):
    path = _save_image(tmp_path / "a.png")
    results = [(path, _instances([BOX], scores=[0.875], classes=[1]), None, 12.0)]
    data = build_predictions(results, ["wood", "metal", "glass"], model="model_final.pth", threshold=0.1)

    assert data["info"]["model"] == "model_final.pth"
    assert data["info"]["score_threshold"] == 0.1
    assert data["images"] == [{"id": 1, "file_name": "a.png", "width": WIDTH, "height": HEIGHT}]
    # Every model class is listed, also those that were not detected.
    assert data["categories"] == [{"id": 1, "name": "wood"}, {"id": 2, "name": "metal"}, {"id": 3, "name": "glass"}]
    assert data["annotations"] == [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 2,
            "bbox": [40.0, 5.0, 15.0, 10.0],
            "area": 150.0,
            "iscrowd": 0,
            "score": 0.875,
        }
    ]


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_boxes_and_masks_use_the_stored_orientation(tmp_path, orientation, suffix):
    path = _save_image(tmp_path / f"a{suffix}", orientation)
    box, mask = _detect_white(path)
    results = [(path, _instances([box], size=mask.shape, masks=[mask]))]
    data = build_predictions(results, ["part"])

    assert (data["images"][0]["width"], data["images"][0]["height"]) == (WIDTH, HEIGHT)
    annotation = data["annotations"][0]
    assert annotation["bbox"] == [40, 5, 15, 10]
    xs, ys = annotation["segmentation"][0][::2], annotation["segmentation"][0][1::2]
    assert (min(xs), min(ys), max(xs), max(ys)) == (40.5, 5.5, 54.5, 14.5)


def test_rotation_changes_the_box(tmp_path):
    # Guards the test above: detection really sees a rotated image.
    path = _save_image(tmp_path / "a.jpg", orientation=6)
    box, mask = _detect_white(path)
    assert mask.shape == (WIDTH, HEIGHT)
    assert box != BOX
    assert read_stored_size(path) == (WIDTH, HEIGHT, 6)


def test_box_and_mask_conversion_agree():
    for orientation in range(1, 9):
        shape = (WIDTH, HEIGHT) if orientation >= 5 else (HEIGHT, WIDTH)
        mask = np.zeros(shape, np.uint8)
        mask[3:9, 10:30] = 1
        ys, xs = np.where(mask_to_stored(mask, orientation))
        expected = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        assert box_to_stored([10, 3, 30, 9], WIDTH, HEIGHT, orientation) == expected


def test_image_without_detections_is_kept(tmp_path):
    paths = [_save_image(tmp_path / name) for name in ("a.png", "b.png")]
    data = build_predictions([(paths[0], _instances([])), (paths[1], _instances([BOX]))], ["part"])
    assert [image["file_name"] for image in data["images"]] == ["a.png", "b.png"]
    assert [annotation["image_id"] for annotation in data["annotations"]] == [2]


def test_missing_class_names(tmp_path):
    path = _save_image(tmp_path / "a.png")
    data = build_predictions([(path, _instances([BOX], classes=[2]))])
    assert [category["name"] for category in data["categories"]] == ["class_0", "class_1", "class_2"]


def test_duplicate_file_names_are_rejected(tmp_path):
    (tmp_path / "x").mkdir()
    paths = [_save_image(tmp_path / "a.png"), _save_image(tmp_path / "x" / "a.png")]
    with pytest.raises(PredictionSaveError, match="same file name"):
        build_predictions([(path, _instances([])) for path in paths])


def test_changed_or_missing_image_is_rejected(tmp_path):
    path = _save_image(tmp_path / "a.png")
    with pytest.raises(PredictionSaveError, match="size changed"):
        build_predictions([(path, _instances([], size=(10, 10)))])
    with pytest.raises(PredictionSaveError, match="Could not read"):
        build_predictions([(str(tmp_path / "gone.png"), _instances([]))])


def test_encode_mask():
    from pycocotools import mask as mask_util

    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    assert encode_mask(mask) is None

    mask[5:20, 5:20] = 1
    assert isinstance(encode_mask(mask), list)

    with_hole, two_parts, line = mask.copy(), mask.copy(), np.zeros_like(mask)
    with_hole[10:12, 10:12] = 0
    two_parts[30:35, 30:35] = 1
    line[5, 5:20] = 1
    for complex_mask in (with_hole, two_parts, line):
        encoded = encode_mask(complex_mask)
        assert isinstance(encoded["counts"], str)
        assert np.array_equal(mask_util.decode(encoded), complex_mask)


def test_written_json_loads_with_the_coco_api(tmp_path):
    from pycocotools.coco import COCO

    path = _save_image(tmp_path / "a.png")
    ring = np.zeros((HEIGHT, WIDTH), bool)
    ring[5:30, 5:30] = True
    ring[10:20, 10:20] = False
    results = [(path, _instances([[5, 5, 30, 30]], masks=[ring]))]
    output = tmp_path / "out.json"
    write_predictions(build_predictions(results, ["part"]), output)

    coco = COCO(str(output))
    assert np.array_equal(coco.annToMask(coco.loadAnns([1])[0]).astype(bool), ring)
    assert json.loads(output.read_text())["annotations"][0]["area"] == ring.sum()


def test_csv(tmp_path):
    paths = [_save_image(tmp_path / name) for name in ("a.png", "b.png")]
    results = [(paths[0], _instances([BOX, [0, 0, 5, 5]], scores=[0.5, 0.25])), (paths[1], _instances([]))]
    output = tmp_path / "out.csv"
    write_predictions(build_predictions(results, ["part"]), output)

    rows = list(csv.DictReader(output.open()))
    assert [row["file_name"] for row in rows] == ["a.png", "a.png", "b.png"]
    assert [rows[0][key] for key in ("class", "score", "x1", "y1", "x2", "y2")] == [
        "part",
        "0.5",
        "40.0",
        "5.0",
        "55.0",
        "15.0",
    ]
    assert rows[2]["class"] == rows[2]["score"] == ""


def test_verdict_is_saved(tmp_path):
    paths = [_save_image(tmp_path / name) for name in ("a.png", "b.png", "c.png")]
    results = [
        (paths[0], _instances([BOX, BOX], scores=[0.5, 0.9], classes=[0, 1])),
        (paths[1], _instances([BOX], classes=[1])),
        (paths[2], _instances([])),
    ]
    data = build_predictions(results, ["hole", "knot"], threshold=0.3, ng_classes=["hole"])
    assert [image["verdict"] for image in data["images"]] == ["NG", "OK", "OK"]
    assert data["info"]["ng_classes"] == ["hole"]
    write_predictions(data, tmp_path / "out.csv")
    rows = list(csv.DictReader((tmp_path / "out.csv").open()))
    assert [row["verdict"] for row in rows] == ["NG", "NG", "OK", "OK"]
    assert "verdict" not in build_predictions(results, ["hole", "knot"])["images"][0]


@pytest.mark.parametrize("tab_name", ["inference", "deploy"])
def test_save_button(tmp_path, monkeypatch, tab_name):
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

    app = QApplication.instance() or QApplication([])
    from alchemydetect.gui.deploy_tab import DeployTab
    from alchemydetect.gui.inference_tab import InferenceTab

    shown = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, kind=kind: shown.append((kind, args[2])))
    output = tmp_path / "result"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), "COCO JSON (*.json)"))

    tab = {"inference": InferenceTab, "deploy": DeployTab}[tab_name]()
    assert app is not None and not tab._save_btn.isEnabled()

    tab._class_names = ["part"]
    tab._start_run("/models/model_final.pth", 0.1)
    tab._on_result(_save_image(tmp_path / "a.png"), _instances([BOX]), np.zeros((4, 4, 3), np.uint8), 1.0)
    assert not tab._save_btn.isEnabled()  # still running
    tab._on_finished()
    assert tab._save_btn.isEnabled()

    tab._class_names = ["other"]  # another model loaded after the run
    tab._save_btn.click()
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["categories"] == [{"id": 1, "name": "part"}]
    assert data["info"]["model"] == "model_final.pth"
    assert data["info"]["score_threshold"] == 0.1
    assert shown.pop()[0] == "information"

    tab._run_info["class_names"] = []
    tab._save_btn.click()
    assert shown.pop()[0] == "warning"

    tab._results.append(tab._results[0])
    tab._save_btn.click()
    assert shown.pop()[0] == "critical"
