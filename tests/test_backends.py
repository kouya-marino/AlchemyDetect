"""Tests for the training backends that don't need the optional packages."""

import json
import os
import types

import cv2
import numpy as np
import pytest
from PIL import Image

from alchemydetect.core.backends import (
    get_backend,
    libreyolo_backend,
    nanodet_backend,
    rfdetr_backend,
    ultralytics_backend,
    yolo_files,
)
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


NO_CHECKS = types.SimpleNamespace(after_iteration=lambda iteration, save: None)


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
    with pytest.raises(ValueError, match="rotation tag"):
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


def test_yolo_dataset(tmp_path):
    count, data_file = yolo_files.write_dataset(_rfdetr_job(str(tmp_path)), tmp_path / "set")
    data = json.loads(data_file.read_text())
    assert count == 2 and data["names"] == {"0": "net", "1": "hole"}
    images = (tmp_path / "set" / "train.txt").read_text().split("\n")
    assert len(images) == 2 and all(cv2.imread(path) is not None for path in images)
    labels = [(tmp_path / "set" / "labels" / "train" / f"{i:06d}.txt").read_text() for i in (1, 2)]
    assert labels[0] == ""  # an image without objects is trained on, with an empty label file
    assert labels[1] == "1 0.091667 0.183333 0.150000 0.300000"
    assert (tmp_path / "set" / "val.txt").read_text() == images[1]


def test_yolo_labels_stay_inside_the_image():
    join = ultralytics_backend._join_polygons
    ann = {"bbox": [-5, 20, 25, 20], "segmentation": [[-5, 20, 20, 20, 20, 40]]}
    assert yolo_files._label_lines(ann, 0, 40, 30) == ["0 0.250000 0.833333 0.500000 0.333333"]
    (line,) = yolo_files._label_lines(ann, 0, 40, 30, join)
    values = [float(v) for v in line.split()[1:]]
    assert len(values) == 6 and min(values) >= 0 and max(values) <= 1
    assert yolo_files._label_lines({"bbox": [50, 0, 10, 10]}, 0, 40, 30) == []
    with pytest.raises(ValueError, match="RLE"):
        yolo_files._label_lines({**ann, "segmentation": {"counts": "x"}}, 0, 40, 30, join)


@pytest.mark.parametrize("count, most, fewest", [(3, 1, 0), (10, 1, 1), (25, 3, 2)])
def test_yolo_image_choice(count, most, fewest):
    images = list(range(10))
    chosen = yolo_files._choose(images, count)
    uses = [chosen.count(i) for i in images]
    assert len(chosen) == count and (max(uses), min(uses)) == (most, fewest)
    assert yolo_files._choose(images, count) == chosen  # repeatable


@pytest.mark.parametrize("max_iter, batch_size", [(1, 1), (7, 2), (100, 8), (1000, 2), (1003, 4)])
def test_libreyolo_epochs_give_the_wanted_iterations(temp_dir, max_iter, batch_size):
    path = os.path.join(temp_dir, "train.json")
    with open(path, "w") as f:
        json.dump({"images": [{"id": i} for i in range(59)]}, f)
    job = TrainJob("YOLOX (Nano)", temp_dir, path, temp_dir, max_iter=max_iter, batch_size=batch_size)
    epochs, images = libreyolo_backend.plan_epochs(job)
    assert images % batch_size == 0
    assert abs(epochs * images // batch_size - max_iter) <= epochs / 2
    assert epochs == 1 or images >= 59 - batch_size


def test_yolo_stops_at_the_requested_iteration():
    messages = []
    reporter = TrainReporter(types.SimpleNamespace(put=messages.append), types.SimpleNamespace(is_set=lambda: False))
    job = TrainJob("YOLO26 (Nano)", "", "", "", max_iter=40, batch_size=2)
    on_batch = ultralytics_backend._make_callbacks(job, reporter, NO_CHECKS)["on_train_batch_end"]
    trainer = types.SimpleNamespace(loss=3.0, stop=False)
    for _ in range(39):
        on_batch(trainer)
    assert not trainer.stop
    on_batch(trainer)
    assert trainer.stop
    assert [(m["iter"], m["total_loss"]) for m in messages] == [(20, 1.5), (40, 1.5)]


def test_yolo_missing_package_message_names_the_license(monkeypatch):
    monkeypatch.setattr(ultralytics_backend, "find_spec", lambda name: None)
    assert "AGPL-3.0" in ultralytics_backend.missing_packages()


# --- NanoDet --------------------------------------------------------------- #
def test_nanodet_learning_rate():
    factors = [nanodet_backend.learning_rate_factor(i, 1000) for i in range(1000)]
    assert (
        factors[0] < 0.02
        and max(factors) == pytest.approx(1, abs=0.03)
        and factors[-1] == pytest.approx(0.05, abs=0.01)
    )
    assert nanodet_backend.learning_rate_factor(0, 1) == pytest.approx(1)  # no warmup in a tiny training


def test_nanodet_batches(tmp_path):
    job = _rfdetr_job(str(tmp_path))
    job.image_size, job.batch_size, job.max_iter = 64, 3, 5
    dataset, num_classes = nanodet_backend._load_dataset(job)
    assert (len(dataset), num_classes) == (2, 2)
    batches = list(nanodet_backend._batches(dataset, job))
    assert len(batches) == 5 and batches[0]["img"].shape == (3, 3, 64, 64)
    labels = {int(label) for batch in batches for classes in batch["gt_labels"] for label in classes}
    assert labels == {1}  # "hole" is the second class by id
    assert any(len(boxes) == 0 for batch in batches for boxes in batch["gt_bboxes"])  # image without objects


def test_nanodet_trains_and_loads_again(tmp_path, monkeypatch):
    import torch

    from alchemydetect.third_party.nanodet import NanoDetPlus

    # Stands in for the COCO weights: the right tensors, for 80 classes.
    pretrained = {f"avg_model.{name}": value for name, value in NanoDetPlus("1.0x", 80).state_dict().items()}
    torch.save({"state_dict": pretrained}, tmp_path / "coco.ckpt")
    monkeypatch.setattr(nanodet_backend, "download_weights", lambda url: tmp_path / "coco.ckpt")
    job = _rfdetr_job(str(tmp_path))
    job.model_name, job.device = "NanoDet-Plus (m, 320)", "cpu"
    job.image_size, job.batch_size, job.max_iter, job.output_dir = 64, 2, 2, str(tmp_path)
    reporter = TrainReporter(types.SimpleNamespace(put=lambda m: None), types.SimpleNamespace(is_set=lambda: False))

    nanodet_backend.train(job, reporter, NO_CHECKS)
    detect = nanodet_backend.load_detector(str(tmp_path / "model_final.pth"), 0.05, "cpu")
    image = np.random.default_rng(0).integers(0, 255, (30, 60, 3), dtype=np.uint8)
    instances = detect(image)
    assert instances.image_size == (30, 60)
    again = nanodet_backend.load_detector(str(tmp_path / "model_final.pth"), 0.05, "cpu")(image)
    assert torch.equal(instances.pred_boxes.tensor, again.pred_boxes.tensor)
    assert len(nanodet_backend.load_detector(str(tmp_path / "model_final.pth"), 1.1, "cpu")(image)) == 0


def test_copied_code_comes_with_its_license():
    import alchemydetect.third_party.nanodet as nanodet

    folder = os.path.dirname(nanodet.__file__)
    with open(os.path.join(folder, "LICENSE")) as f:
        assert "Apache License" in f.read()
    for name in os.listdir(folder):
        if name.endswith(".py") and name != "__init__.py":
            with open(os.path.join(folder, name)) as f:
                assert "Copyright" in f.read(200)


class _Harmful:
    def __reduce__(self):
        return os.mkdir, ("should_not_exist",)


class ModelCheckpoint:
    """Stands in for the class that is named in some of the weights files."""


def test_nanodet_weights_files_cannot_run_code(tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    torch.save({"state_dict": {}, "extra": _Harmful()}, tmp_path / "bad.ckpt")
    with pytest.raises(Exception, match="Not allowed in a weights file"):
        torch.load(tmp_path / "bad.ckpt", weights_only=False, pickle_module=nanodet_backend._TensorsOnly)
    assert not (tmp_path / "should_not_exist").exists()


def test_nanodet_weights_files_may_name_the_lightning_class(tmp_path, monkeypatch):
    import sys

    import torch

    name = "pytorch_lightning.callbacks.model_checkpoint"
    for part in ("pytorch_lightning", "pytorch_lightning.callbacks", name):  # works without the package
        monkeypatch.setitem(sys.modules, part, types.ModuleType(part))
    sys.modules[name].ModelCheckpoint = ModelCheckpoint
    monkeypatch.setattr(ModelCheckpoint, "__module__", name)
    torch.save({"state_dict": {"a": torch.ones(2)}, "callbacks": {ModelCheckpoint: 1}}, tmp_path / "ok.ckpt")
    loaded = torch.load(tmp_path / "ok.ckpt", weights_only=False, pickle_module=nanodet_backend._TensorsOnly)
    assert loaded["callbacks"] == {"ModelCheckpoint": 1} and loaded["state_dict"]["a"].tolist() == [1, 1]


def test_yolo26_pads_like_the_exported_model(monkeypatch):
    # Otherwise the same model gives other scores in the Inference tab than in the Deploy tab.
    calls = []

    class Model:
        overrides = {"imgsz": 640}

        def predict(self, image, **options):
            calls.append(options)
            return [None]

    monkeypatch.setattr(ultralytics_backend, "missing_packages", lambda: None)
    monkeypatch.setattr(ultralytics_backend, "_load", lambda path: Model())
    monkeypatch.setattr(ultralytics_backend, "_to_instances", lambda result, image_size: image_size)
    detect = ultralytics_backend.load_detector("model_final.pth", 0.5, "cpu")
    assert detect(np.zeros((30, 40, 3), np.uint8)) == (30, 40)
    assert calls[0]["rect"] is False and calls[0]["imgsz"] == 640


@pytest.mark.parametrize("backend", [ultralytics_backend, libreyolo_backend])
def test_slivers_from_the_padding_are_left_out(backend):
    import types

    import torch

    boxes = types.SimpleNamespace(
        xyxy=torch.tensor([[5, 0, 60, 0.4], [10, 10, 20, 20]]), conf=torch.tensor([0.9, 0.8]), cls=torch.tensor([0, 1])
    )
    boxes.cpu = lambda: boxes
    found = backend._to_instances(types.SimpleNamespace(boxes=boxes, masks=None), (64, 64))
    assert found.pred_boxes.tensor.tolist() == [[10, 10, 20, 20]] and found.pred_classes.tolist() == [1]
