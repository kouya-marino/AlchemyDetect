"""Tests for running the validation, which is shared by all backends."""

import json
import os

import cv2
import numpy as np
import pytest
import torch
from detectron2.structures import Boxes, Instances

from alchemydetect.core.model_info import read_model_info, write_model_info
from alchemydetect.core.tiling import TileSettings
from alchemydetect.core.train_job import TrainJob
from alchemydetect.core.validation import publish, score_model


def _job(temp_dir, **options):
    """Two 200 x 100 images. The first one has a white square, labelled as class id 7."""
    image = np.zeros((100, 200, 3), np.uint8)
    cv2.imwrite(os.path.join(temp_dir, "b.png"), image)
    image[20:40, 120:140] = 255
    cv2.imwrite(os.path.join(temp_dir, "a.png"), image)
    truth = {
        "images": [
            {"id": i, "file_name": name, "width": 200, "height": 100} for i, name in ((4, "a.png"), (9, "b.png"))
        ],
        "annotations": [
            {"id": 1, "image_id": 4, "category_id": 7, "bbox": [120, 20, 20, 20], "area": 400, "iscrowd": 0}
        ],
        "categories": [{"id": 7, "name": "dog"}, {"id": 3, "name": "cat"}],
    }
    path = os.path.join(temp_dir, "val.json")
    with open(path, "w") as f:
        json.dump(truth, f)
    return TrainJob("Faster R-CNN (R50-FPN)", temp_dir, "train.json", "", val_json=path, val_images=temp_dir, **options)


def _detect_white(image):
    ys, xs = np.nonzero(image[:, :, 0] > 128)
    boxes = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]] if len(xs) else np.zeros((0, 4))
    instances = Instances(image.shape[:2])
    instances.pred_boxes = Boxes(torch.tensor(np.array(boxes), dtype=torch.float32))
    instances.scores = torch.full((len(boxes),), 0.9)
    instances.pred_classes = torch.ones(len(boxes), dtype=torch.int64)  # second class by ascending id: 7
    return instances


@pytest.mark.parametrize("tiling", [None, TileSettings(size=100, overlap=0.3)])
def test_validate(temp_dir, tiling):
    job = _job(temp_dir, tiling=tiling, ng_classes=["dog"])
    write_model_info(temp_dir, tiling=tiling, ng_classes=["dog"])
    scored = score_model(_detect_white, job)
    publish(scored, job, chosen_iteration=40)
    report = scored.report
    assert report["total"]["found"] == 1 and report["total"]["missed"] == report["total"]["false"] == 0
    assert report["total"]["ap50"] == pytest.approx(1)
    assert read_model_info(temp_dir)["suggested_threshold"] == report["verdict"]["suggested_threshold"]
    with open(os.path.join(temp_dir, "validation_predictions.json")) as f:
        assert json.load(f)["annotations"][0]["category_id"] == 7
    with open(os.path.join(temp_dir, "validation_scores.json")) as f:
        assert json.load(f)["chosen_iteration"] == 40


def test_validation_can_be_stopped(temp_dir):
    def stop():
        raise SystemExit

    with pytest.raises(SystemExit):
        score_model(_detect_white, _job(temp_dir), stop)


def test_wrong_image_size_is_an_error(temp_dir):
    job = _job(temp_dir)
    cv2.imwrite(os.path.join(temp_dir, "b.png"), np.zeros((200, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="differs"):
        score_model(_detect_white, job)
