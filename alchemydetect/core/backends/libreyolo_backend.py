"""YOLOv9 and YOLOX models through LibreYOLO (MIT), an optional install: ``alchemydetect[libreyolo]``.

The pretrained weights are under MIT (YOLOv9) and Apache-2.0 (YOLOX).
"""

import json
import os
import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from alchemydetect.core.candidates import CandidateSpec, in_image
from alchemydetect.core.model_catalog import get_entry
from alchemydetect.core.train_job import REPORT_PERIOD

from .yolo_files import download_weights, write_dataset

WEIGHTS_FILENAME = "model_final.pth"
WEIGHTS_URL = "https://huggingface.co/LibreYOLO/{0}/resolve/main/{0}.pt"


def missing_packages():
    if find_spec("libreyolo"):
        return None
    return 'YOLOv9 and YOLOX models need an extra package. Install it with:\n\npip install "alchemydetect[libreyolo]"'


def train(job, reporter, checks):
    from libreyolo import LibreYOLO
    from libreyolo.training.trainer import BaseTrainer

    work_dir = job.work_dir
    epochs, images_per_epoch = plan_epochs(job)
    _, data_file = write_dataset(job, work_dir / "dataset", count=images_per_epoch)

    reporter.log("Downloading pretrained weights if needed...")
    reporter.status("downloading")
    device = "0" if job.device == "cuda" else "cpu"
    weights = download_weights(WEIGHTS_URL.format(get_entry(job.model_name)["variant"]))
    model = LibreYOLO(str(weights), device=device)

    original = BaseTrainer._training_loss_values
    BaseTrainer._training_loss_values = _reporting(original, reporter, checks)
    reporter.log("Weights loaded. Starting training...")
    reporter.status("running")
    try:
        model.train(
            data=str(data_file),
            project=str(work_dir),
            name="run",
            device=device,
            imgsz=job.image_size,
            epochs=epochs,
            batch=job.batch_size,
            optimizer="AdamW",
            lr0=job.lr,
            # Counted in epochs, so the defaults would fill a short training completely.
            warmup_epochs=min(3, epochs // 10),
            no_aug_epochs=min(15, epochs // 5),
            workers=min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0,
            patience=0,
            eval_interval=epochs,
            save_period=epochs,
        )
    finally:
        BaseTrainer._training_loss_values = original

    # The averaged weights of the last iteration. "best.pt" is chosen by a validation score.
    final = Path(job.output_dir) / WEIGHTS_FILENAME
    shutil.copyfile(next(work_dir.glob("run*/weights/last.pt")), final)


def plan_epochs(job):
    """Return (epochs, images per epoch) for the wanted number of iterations.

    LibreYOLO only counts in epochs. An epoch here is about one pass over all images or more, or a
    part of them if there are more images than the training needs.
    """
    num_images = len(json.loads(Path(job.train_json).read_text(encoding="utf-8"))["images"])
    epochs = max(1, job.max_iter * job.batch_size // num_images)
    return epochs, max(1, round(job.max_iter / epochs)) * job.batch_size


def _reporting(original, reporter, checks):
    """Wrap the method that LibreYOLO calls after every batch, as it has no callback for that."""
    done = 0

    def loss_values(trainer, outputs, total_loss):
        nonlocal done
        reporter.stop_if_requested()
        loss, parts = original(trainer, outputs, total_loss)
        done += 1
        if done % REPORT_PERIOD == 0:
            reporter.metrics(done, loss)

        def save(path):
            trainer._save_checkpoint(trainer.current_epoch, loss, is_best=False)
            shutil.copyfile(trainer.save_dir / "weights" / "last.pt", path)

        checks.after_iteration(done, save)
        return loss, parts

    return loss_values


def _load(weights_path, device):
    from libreyolo import LibreYOLO

    with tempfile.TemporaryDirectory() as temp_dir:
        copy = Path(temp_dir) / "model.pt"  # LibreYOLO goes by this suffix
        shutil.copyfile(weights_path, copy)
        return LibreYOLO(str(copy), device="0" if device == "cuda" else "cpu")


def load_detector(weights_path, threshold, device, config_path=None):
    missing = missing_packages()
    if missing:
        raise RuntimeError(missing)
    model = _load(weights_path, device)

    def detect(image_bgr):
        result = model.predict(image_bgr, conf=threshold, color_format="bgr")
        return _to_instances(result, image_bgr.shape[:2])

    return detect


def _to_instances(result, image_size):
    """Convert a LibreYOLO result to Detectron2 ``Instances``, best score first."""
    import torch
    from detectron2.structures import Boxes, Instances

    scores = torch.as_tensor(result.boxes.conf).cpu().float().reshape(-1)
    order = scores.argsort(descending=True, stable=True)
    instances = Instances(image_size)
    instances.pred_boxes = Boxes(torch.as_tensor(result.boxes.xyxy).cpu().float().reshape(-1, 4)[order])
    instances.pred_boxes.clip(image_size)
    instances.scores = scores[order]
    instances.pred_classes = torch.as_tensor(result.boxes.cls).cpu().long().reshape(-1)[order]
    return instances[in_image(instances.pred_boxes.tensor)]


def export_graph(weights_path):
    import torch

    model = _load(weights_path, "cpu")
    network, size = model.model.eval(), model._get_input_size()
    is_yolox = type(model).__name__ == "LibreYOLOX"

    class Graph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = network

        def forward(self, image):
            return _decode_yolox(self.network(image), size) if is_yolox else self._yolo9(image)

        def _yolo9(self, image):
            found = self.network(image)["predictions"].transpose(1, 2)
            return found[..., :4], found[..., 4:]

    if is_yolox:
        how = {"resize": "pad_corner_smooth", "color": "BGR", "several_classes": False}
    else:
        corner = (model.letterbox_pad or "topleft") == "topleft"
        how = {"resize": "pad_corner" if corner else "pad_center", "color": "RGB", "std": (255.0, 255.0, 255.0)}
    return Graph(), CandidateSpec(image_size=size, nms_iou=0.45, **how), False


def _decode_yolox(levels, size):
    """YOLOX gives offsets from grid cells, per level of detail."""
    import torch

    boxes, scores = [], []
    for level in levels:
        cells = level.shape[-1]
        stride = size / cells
        steps = torch.arange(cells, dtype=level.dtype, device=level.device)
        rows, columns = torch.meshgrid(steps, steps, indexing="ij")
        grid = torch.stack([columns, rows], dim=-1).reshape(1, -1, 2)
        found = level.flatten(2).transpose(1, 2)
        center, half = (found[..., :2] + grid) * stride, found[..., 2:4].exp() * stride / 2
        boxes.append(torch.cat([center - half, center + half], dim=-1))
        scores.append(found[..., 4:5] * found[..., 5:])
    return torch.cat(boxes, dim=1), torch.cat(scores, dim=1)
