"""YOLO26 models of Ultralytics, an optional install: ``pip install alchemydetect[yolo26]``.

Ultralytics is licensed under AGPL-3.0, unlike AlchemyDetect itself. Nothing here is imported
unless such a model is used.
"""

import json
import math
import os
import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from alchemydetect.core.model_catalog import get_entry
from alchemydetect.core.train_job import REPORT_PERIOD

WEIGHTS_FILENAME = "model_final.pth"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{}.pt"

# Same floor as Detectron2, so that validation scores of both can be compared.
MIN_SCORE = 0.05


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
    os.environ["YOLO_CONFIG_DIR"] = str(_cache_dir())
    from ultralytics import YOLO, settings

    off = {
        name: False for name in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "wandb") if name in settings
    }
    if any(settings[name] for name in off):
        settings.update(off)
    return YOLO


def _cache_dir():
    import torch

    path = Path(torch.hub.get_dir()) / "alchemydetect"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pretrained_weights(variant):
    """Download the pretrained weights once and return their path."""
    import torch

    path = _cache_dir() / f"{variant}.pt"
    if not path.exists():
        torch.hub.download_url_to_file(WEIGHTS_URL.format(variant), str(path), progress=False)
    return path


def train(job, reporter):
    YOLO = _import_yolo()
    reporter.log("YOLO26 uses Ultralytics, which is licensed under AGPL-3.0: https://ultralytics.com/license")

    work_dir = Path(job.output_dir).resolve() / "yolo"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    entry = get_entry(job.model_name)
    num_images, data_file = _write_dataset(job, work_dir / "dataset", entry["task"] == "instance_segmentation")

    reporter.log("Downloading pretrained weights if needed...")
    reporter.status("downloading")
    model = YOLO(str(_pretrained_weights(entry["variant"])))
    for event, callback in _make_callbacks(job, reporter).items():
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
    shutil.rmtree(work_dir)
    return load_detector(str(weights), MIN_SCORE, job.device)


def load_detector(weights_path, threshold, device, config_path=None):
    missing = missing_packages()
    if missing:
        raise RuntimeError(missing)
    YOLO = _import_yolo()
    with tempfile.TemporaryDirectory() as temp_dir:
        copy = Path(temp_dir) / "model.pt"  # Ultralytics insists on this suffix
        shutil.copyfile(weights_path, copy)
        model = YOLO(str(copy))
    image_size = model.overrides["imgsz"]

    def detect(image_bgr):
        result = model.predict(
            image_bgr,
            imgsz=image_size,
            conf=threshold,
            device=0 if device == "cuda" else "cpu",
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
    return instances


def _write_dataset(job, dataset_dir, with_masks):
    """Write the image folder and label files Ultralytics expects.

    Returns:
        (number of training images, path of the dataset description).
    """
    from alchemydetect.core.dataset_filter import is_object

    coco = json.loads(Path(job.train_json).read_text(encoding="utf-8"))
    categories = sorted(coco["categories"], key=lambda cat: cat["id"])
    class_index = {cat["id"]: i for i, cat in enumerate(categories)}
    by_image = {}
    for ann in coco["annotations"]:
        if is_object(ann):
            by_image.setdefault(ann["image_id"], []).append(ann)

    images_dir, labels_dir = dataset_dir / "images" / "train", dataset_dir / "labels" / "train"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    files, sample = [], None
    for number, img in enumerate(coco["images"], start=1):
        source = Path(job.train_images, img["file_name"]).resolve()
        target = images_dir / f"{number:06d}{source.suffix.lower()}"  # unique, whatever the folders
        _link_or_copy(source, target)
        files.append(str(target))
        lines = [
            line
            for ann in by_image.get(img["id"], [])
            for line in _label_lines(ann, class_index[ann["category_id"]], img["width"], img["height"], with_masks)
        ]
        (labels_dir / f"{number:06d}.txt").write_text("\n".join(lines), encoding="utf-8")
        if lines and sample is None:
            sample = str(target)

    # Ultralytics insists on validation images. Its scores are not used, so one image is enough.
    (dataset_dir / "train.txt").write_text("\n".join(files), encoding="utf-8")
    (dataset_dir / "val.txt").write_text(sample or files[0], encoding="utf-8")
    data_file = dataset_dir / "data.yaml"
    data = {
        "path": str(dataset_dir),
        "train": "train.txt",
        "val": "val.txt",
        "names": {i: cat["name"] for i, cat in enumerate(categories)},
    }
    data_file.write_text(json.dumps(data), encoding="utf-8")  # JSON is valid YAML
    return len(files), data_file


def _link_or_copy(source, target):
    """Avoid a second copy of the images where the file system allows it."""
    for link in (os.symlink, os.link):
        try:
            return link(source, target)
        except OSError:
            continue
    shutil.copyfile(source, target)


def _label_lines(ann, class_index, width, height, with_masks):
    """Return the label lines of an object: class, then the box or outline relative to the image size.

    Ultralytics skips a whole image if one coordinate is outside of it, so they are clipped.
    """
    x, y, w, h = ann["bbox"]
    left, top, right, bottom = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if right <= left or bottom <= top:
        return []
    if not with_masks:
        center_x, center_y = (left + right) / 2 / width, (top + bottom) / 2 / height
        return [
            f"{class_index} {center_x:.6f} {center_y:.6f} {(right - left) / width:.6f} {(bottom - top) / height:.6f}"
        ]
    if isinstance(ann["segmentation"], dict):
        raise ValueError("YOLO26 Seg models need masks stored as polygons, but this dataset has RLE masks")
    points = _join_polygons([polygon for polygon in ann["segmentation"] if len(polygon) >= 6])
    if not points:
        return []
    limits = (width, height)
    values = " ".join(f"{min(max(value / limits[i % 2], 0), 1):.6f}" for i, value in enumerate(points))
    return [f"{class_index} {values}"]


def _join_polygons(polygons):
    """Join the parts of one object to a single outline, because a label can only have one."""
    if len(polygons) <= 1:
        return polygons[0] if polygons else []
    from ultralytics.data.converter import merge_multi_segment

    return [float(v) for part in merge_multi_segment(polygons) for point in part for v in point]


def _make_callbacks(job, reporter):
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

    return {"on_train_start": on_train_start, "on_train_batch_end": on_train_batch_end}
