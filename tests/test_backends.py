"""Tests for the training backends that don't need the optional packages."""

import json
import os
import types

import cv2
import numpy as np
import pytest
from PIL import Image

from alchemydetect.core.backends import get_backend, rfdetr_backend
from alchemydetect.core.model_catalog import MODEL_ZOO
from alchemydetect.core.train_job import TrainJob, TrainReporter


@pytest.mark.parametrize("name", sorted({entry["backend"] for entry in MODEL_ZOO.values()}))
def test_backend_interface(name):
    backend = get_backend(name)
    for function in ("missing_packages", "train", "load_detector"):
        assert callable(getattr(backend, function))


def test_unknown_backend():
    with pytest.raises(ValueError, match="from_the_future"):
        get_backend("from_the_future")


def test_reporter_stops_the_process():
    messages = []
    event = types.SimpleNamespace(is_set=lambda: True)
    with pytest.raises(SystemExit):
        TrainReporter(types.SimpleNamespace(put=messages.append), event).stop_if_requested()
    assert messages[0]["type"] == "log"


def _rfdetr_job(temp_dir):
    for name in ("a.png", "b.png"):
        cv2.imwrite(os.path.join(temp_dir, name), np.zeros((30, 60, 3), np.uint8))
    coco = {
        "images": [{"id": i, "file_name": name, "width": 60, "height": 30} for i, name in ((5, "a.png"), (8, "b.png"))],
        "annotations": [{"id": 1, "image_id": 8, "category_id": 4, "bbox": [1, 1, 9, 9], "area": 81, "iscrowd": 0}],
        # "net" is also the supercategory of another class: RF-DETR would drop it.
        "categories": [{"id": 4, "name": "hole", "supercategory": "net"}, {"id": 2, "name": "net"}],
    }
    path = os.path.join(temp_dir, "train.json")
    with open(path, "w") as f:
        json.dump(coco, f)
    return TrainJob("RF-DETR (Nano)", temp_dir, path, temp_dir)


def test_rfdetr_dataset(tmp_path):
    count, names = rfdetr_backend._write_dataset(_rfdetr_job(str(tmp_path)), tmp_path / "set")
    assert (count, names) == (2, ["net", "hole"])
    train = json.loads((tmp_path / "set" / "train" / "_annotations.coco.json").read_text())
    assert train["categories"] == [{"id": 1, "name": "net"}, {"id": 2, "name": "hole"}]
    assert train["annotations"][0]["category_id"] == 2
    assert all(os.path.isabs(img["file_name"]) and os.path.exists(img["file_name"]) for img in train["images"])
    valid = json.loads((tmp_path / "set" / "valid" / "_annotations.coco.json").read_text())
    assert [img["id"] for img in valid["images"]] == [8]  # one with an object


def test_rfdetr_rejects_images_rotated_by_exif(tmp_path):
    job = _rfdetr_job(str(tmp_path))
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (60, 30)).save(tmp_path / "a.png", exif=exif)
    with pytest.raises(ValueError, match="30 x 60"):
        rfdetr_backend._write_dataset(job, tmp_path / "set")


@pytest.mark.parametrize("with_masks", [True, False])
def test_rfdetr_results(with_masks):
    found = types.SimpleNamespace(
        xyxy=np.array([[0, 0, 10, 10], [5, 5, 70, 20], [1, 1, 2, 2]], dtype=np.float64),
        confidence=np.array([0.3, 0.8, 0.9]),
        class_id=np.array([1, 0, 2]),  # 2 is the extra "no object" class
        mask=np.zeros((3, 30, 60), bool) if with_masks else None,
    )
    instances = rfdetr_backend._to_instances(found, (30, 60), num_classes=2)
    assert instances.pred_classes.tolist() == [0, 1]
    assert instances.scores.tolist() == pytest.approx([0.8, 0.3])
    assert instances.pred_boxes.tensor.tolist() == [[5, 5, 60, 20], [0, 0, 10, 10]]
    assert instances.has("pred_masks") == with_masks


def test_rfdetr_without_detections():
    found = types.SimpleNamespace(
        xyxy=np.zeros((0, 4)), confidence=np.zeros(0), class_id=np.zeros(0, int), mask=np.zeros((0, 30, 60), bool)
    )
    instances = rfdetr_backend._to_instances(found, (30, 60), num_classes=2)
    assert len(instances) == 0 and instances.pred_masks.shape == (0, 30, 60)


def test_rfdetr_model_without_the_package(monkeypatch):
    monkeypatch.setattr(rfdetr_backend, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="pip install"):
        rfdetr_backend.load_detector("model_final.pth", 0.5, "cpu")


def test_load_dialog_needs_no_config_for_other_backends(tmp_path, monkeypatch):
    from alchemydetect.core.model_info import write_model_info
    from alchemydetect.gui import dialogs

    weights = str(tmp_path / "model_final.pth")
    monkeypatch.setattr(dialogs.QFileDialog, "getOpenFileName", lambda *args: (weights, ""))
    write_model_info(tmp_path, "rfdetr", "RF-DETR (Nano)")
    assert dialogs.load_model_dialog(None) == (None, weights)


def test_safe_globals_for_older_torch(monkeypatch):
    import torch

    monkeypatch.delattr(torch.serialization, "safe_globals", raising=False)
    rfdetr_backend._support_older_torch()
    before = set(torch.serialization.get_safe_globals())
    with torch.serialization.safe_globals([types.SimpleNamespace]):
        assert types.SimpleNamespace in torch.serialization.get_safe_globals()
    assert set(torch.serialization.get_safe_globals()) == before
