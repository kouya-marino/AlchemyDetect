"""YOLO26 models of Ultralytics, an optional install: ``pip install alchemydetect[yolo26]``.

Ultralytics is licensed under AGPL-3.0, unlike AlchemyDetect itself. Nothing here is imported
unless such a model is used.
"""

import math
import os
import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from alchemydetect.core.candidates import CandidateSpec, in_image
from alchemydetect.core.model_catalog import get_entry
from alchemydetect.core.train_job import REPORT_PERIOD

from .yolo_files import cache_dir, download_weights, write_dataset

WEIGHTS_FILENAME = "model_final.pth"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{}.pt"


def missing_packages():
    if find_spec("ultralytics"):
        return None
    return (
        'YOLO26 models need an extra package. Install it with:\n\npip install "alchemydetect[yolo26]"\n\n'
        "Please note its license: Ultralytics is under AGPL-3.0. If you give others software that includes it, "
        "or offer it as a service, you may have to publish your source code or buy a license from Ultralytics."
    )


def _import_yolo():
    """Import Ultralytics without its usage statistics, automatic installs and tracking integrations.

    These have to be switched off before the first import. The settings are kept apart from those
    of a separate Ultralytics installation of the user.
    """
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(cache_dir())
    from ultralytics import YOLO, settings

    off = {
        name: False for name in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "wandb") if name in settings
    }
    if any(settings[name] for name in off):
        settings.update(off)
    return YOLO


def train(job, reporter, checks):
    YOLO = _import_yolo()
    reporter.log("YOLO26 uses Ultralytics, which is licensed under AGPL-3.0: https://ultralytics.com/license")

    work_dir = job.work_dir
    entry = get_entry(job.model_name)
    num_images, data_file = write_dataset(
        job, work_dir / "dataset", _join_polygons if entry["task"] == "instance_segmentation" else None
    )

    reporter.log("Downloading pretrained weights if needed...")
    reporter.status("downloading")
    model = YOLO(str(download_weights(WEIGHTS_URL.format(entry["variant"]))))
    for event, callback in _make_callbacks(job, reporter, checks).items():
        model.add_callback(event, callback)
    reporter.log("Weights loaded. Starting training...")
    model.train(
        data=str(data_file),
        project=str(work_dir),
        name="run",
        device=0 if job.device == "cuda" else "cpu",
        imgsz=job.image_size,
        # Ultralytics counts in epochs. The callback stops at the exact number of iterations.
        epochs=math.ceil(job.max_iter * job.batch_size / num_images),
        batch=job.batch_size,
        nbs=job.batch_size,  # update the weights in every iteration, like the other models
        optimizer="AdamW",  # "auto" would ignore the learning rate
        lr0=job.lr,
        momentum=0.9,
        workers=min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0,
        patience=0,
        val=False,
        plots=False,
        verbose=False,
    )

    # The averaged weights of the last iteration. "best.pt" is chosen by a validation score.
    weights = Path(job.output_dir) / WEIGHTS_FILENAME
    shutil.copyfile(work_dir / "run" / "weights" / "last.pt", weights)


def _load(weights_path):
    YOLO = _import_yolo()
    with tempfile.TemporaryDirectory() as temp_dir:
        copy = Path(temp_dir) / "model.pt"  # Ultralytics insists on this suffix
        shutil.copyfile(weights_path, copy)
        return YOLO(str(copy))


def load_detector(weights_path, threshold, device, config_path=None):
    missing = missing_packages()
    if missing:
        raise RuntimeError(missing)
    model = _load(weights_path)
    image_size = model.overrides["imgsz"]

    def detect(image_bgr):
        result = model.predict(
            image_bgr,
            imgsz=image_size,
            conf=threshold,
            device=0 if device == "cuda" else "cpu",
            rect=False,  # pad to a square like the exported model, so that the scores are the same
            retina_masks=True,  # masks in the size of the image
            verbose=False,
        )[0]
        return _to_instances(result, image_bgr.shape[:2])

    return detect


def _to_instances(result, image_size):
    """Convert an Ultralytics result to Detectron2 ``Instances``."""
    from detectron2.structures import Boxes, Instances

    boxes = result.boxes.cpu()
    instances = Instances(image_size)
    instances.pred_boxes = Boxes(boxes.xyxy.float().reshape(-1, 4))
    instances.scores = boxes.conf.float()
    instances.pred_classes = boxes.cls.long()
    if result.masks is not None:
        instances.pred_masks = result.masks.data.cpu().bool()
    return instances[in_image(instances.pred_boxes.tensor)]


def _join_polygons(polygons):
    """Join the parts of one object to a single outline, because a label can only have one."""
    if len(polygons) <= 1:
        return polygons[0] if polygons else []
    from ultralytics.data.converter import merge_multi_segment

    return [float(v) for part in merge_multi_segment(polygons) for point in part for v in point]


def _make_callbacks(job, reporter, checks):
    done = 0

    def on_train_start(trainer):
        reporter.status("running")

    def on_train_batch_end(trainer):
        nonlocal done
        reporter.stop_if_requested()
        done += 1
        if done % REPORT_PERIOD == 0:
            reporter.metrics(done, float(trainer.loss) / job.batch_size)
        if done >= job.max_iter:
            trainer.stop = True

        def save(path):
            trainer.save_model()
            shutil.copyfile(trainer.last, path)

        checks.after_iteration(done, save)

    return {"on_train_start": on_train_start, "on_train_batch_end": on_train_batch_end}


def export_graph(weights_path):
    import torch

    model = _load(weights_path)
    network = model.model.float().fuse().eval()
    head = network.model[-1]
    head.end2end = False  # all candidates, as in training; duplicates are removed afterwards
    for module in network.modules():
        if hasattr(module, "export"):
            module.export, module.format, module.dynamic = True, "onnx", False
    num_classes = head.nc

    class Graph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = network

        def forward(self, image):
            found = self.network(image)
            found, parts = found if isinstance(found, (tuple, list)) else (found, None)
            found = found.transpose(1, 2)
            center, half = found[..., :2], found[..., 2:4] / 2
            boxes = torch.cat([center - half, center + half], dim=-1)
            scores, weights = found[..., 4 : 4 + num_classes], found[..., 4 + num_classes :]
            return (boxes, scores) if parts is None else (boxes, scores, weights, parts)

    spec = CandidateSpec(
        image_size=model.overrides["imgsz"],
        resize="pad_center",
        color="RGB",
        std=(255.0, 255.0, 255.0),
        nms_iou=0.7,
        several_classes=False,
    )
    return Graph(), spec, "parts" if model.task == "segment" else False
