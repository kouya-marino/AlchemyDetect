"""NanoDet-Plus models for small devices. The model code is in ``alchemydetect.third_party.nanodet``."""

import json
import math
import os
import pickle
import sys
from pathlib import Path

from alchemydetect.core.candidates import CandidateSpec
from alchemydetect.core.model_catalog import get_entry
from alchemydetect.core.train_job import REPORT_PERIOD

from .yolo_files import download_weights

WEIGHTS_FILENAME = "model_final.pth"
WEIGHTS_URL = "https://github.com/RangiLyu/nanodet/releases/download/v1.0.0-alpha-1/nanodet-plus-{}_checkpoint.ckpt"

# The settings of the original config files
_NORMALIZE = [[103.53, 116.28, 123.675], [57.375, 57.12, 58.395]]
_AUGMENTATION = {
    "scale": [0.6, 1.4],
    "stretch": [[0.8, 1.2], [0.8, 1.2]],
    "translate": 0.2,
    "flip": 0.5,
    "brightness": 0.2,
    "contrast": [0.6, 1.4],
    "saturation": [0.5, 1.2],
    "normalize": _NORMALIZE,
}
_WEIGHT_DECAY = 0.05
_MAX_GRADIENT = 35
_EMA_DECAY = 0.9998
_MAX_WARMUP = 500


def missing_packages():
    return None  # everything is included


def train(job, reporter, checks):
    import torch

    from alchemydetect.third_party.nanodet import NanoDetPlus

    dataset, num_classes = _load_dataset(job)
    width, weights_name = get_entry(job.model_name)["variant"]
    reporter.log("Downloading pretrained weights if needed...")
    reporter.status("downloading")
    pretrained = download_weights(WEIGHTS_URL.format(weights_name))
    device = torch.device(job.device)
    model = NanoDetPlus(width, num_classes)
    _load_pretrained(model, pretrained)
    model.to(device).train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=job.lr, weight_decay=_WEIGHT_DECAY)
    average = {name: value.detach().clone() for name, value in model.state_dict().items()}

    def save(path):
        settings = {"width": width, "num_classes": num_classes, "image_size": job.image_size}
        torch.save({"state_dict": average, **settings}, path)

    reporter.log("Weights loaded. Starting training...")
    reporter.status("running")
    for iteration, batch in enumerate(_batches(dataset, job)):
        reporter.stop_if_requested()
        model.epoch = iteration * job.batch_size // len(dataset)
        for group in optimizer.param_groups:
            group["lr"] = job.lr * learning_rate_factor(iteration, job.max_iter)
        loss, _ = model.forward_train(_to_device(batch, device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), _MAX_GRADIENT)
        optimizer.step()
        _update_average(average, model, iteration)
        if (iteration + 1) % REPORT_PERIOD == 0:
            reporter.metrics(iteration + 1, loss.item())
        checks.after_iteration(iteration + 1, save)
    save(str(Path(job.output_dir) / WEIGHTS_FILENAME))


def learning_rate_factor(iteration, max_iter):
    """Linear warmup, then a cosine down to 5 percent."""
    warmup = min(_MAX_WARMUP, max_iter // 10)
    factor = 0.05 + 0.95 * (1 + math.cos(math.pi * iteration / max_iter)) / 2
    return factor * min(1.0, (iteration + 1) / (warmup + 1))


def _update_average(average, model, iteration):
    """Average the weights. The newest ones count more at the start, so that short trainings work too."""
    import torch

    share = _EMA_DECAY * math.exp(-(1 + iteration) / 2000) + 1 - _EMA_DECAY
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if value.is_floating_point():
                average[name].lerp_(value, share)
            else:
                average[name].copy_(value)


class _TensorsOnly:
    """Replacement for the ``pickle`` module that can only create tensors and plain containers."""

    class Unpickler(pickle.Unpickler):
        _ALLOWED = {
            ("collections", "OrderedDict"),
            ("torch._utils", "_rebuild_tensor_v2"),
            ("torch", "FloatStorage"),
            ("torch", "LongStorage"),
        }

        def find_class(self, module, name):
            if (module, name) in self._ALLOWED:
                return super().find_class(module, name)
            if (module, name) == ("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint"):
                return name  # only used as the key of settings that are not needed
            raise pickle.UnpicklingError(f"Not allowed in a weights file: {module}.{name}")


def _load_pretrained(model, path):
    """Load the averaged COCO weights, except for the layers that depend on the number of classes."""
    import torch

    # Not weights_only=True: some of these files also name a class of PyTorch Lightning.
    saved = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_TensorsOnly)["state_dict"]
    prefix = "avg_model." if any(name.startswith("avg_model.") for name in saved) else "model."
    saved = {name[len(prefix) :]: value for name, value in saved.items() if name.startswith(prefix)}
    own = model.state_dict()
    missing = [name for name in own if name not in saved]
    if missing:
        raise RuntimeError(f"The pretrained weights don't fit the model, for example {missing[0]} is missing")
    model.load_state_dict({name: saved[name] if saved[name].shape == own[name].shape else own[name] for name in own})


def _load_dataset(job):
    """Return (dataset for training, number of classes)."""
    from alchemydetect.core.dataset_filter import is_object

    coco = json.loads(Path(job.train_json).read_text(encoding="utf-8"))
    class_index = {cat["id"]: i for i, cat in enumerate(sorted(coco["categories"], key=lambda cat: cat["id"]))}
    labels = {img["id"]: ([], [], []) for img in coco["images"]}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        boxes, classes, ignored = labels[ann["image_id"]]
        if is_object(ann):
            boxes.append([x, y, x + w, y + h])
            classes.append(class_index[ann["category_id"]])
        else:
            ignored.append([x, y, x + w, y + h])
    items = [(img, *labels[img["id"]]) for img in coco["images"]]
    return TrainingImages(items, job.train_images, job.image_size), len(class_index)


class TrainingImages:
    """Dataset with augmented training images."""

    def __init__(self, items, image_root, image_size):
        self._items = items
        self._image_root = image_root
        self._image_size = image_size
        self._pipeline = None

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        import cv2
        import numpy as np
        import torch

        from alchemydetect.third_party.nanodet import Pipeline

        if self._pipeline is None:
            self._pipeline = Pipeline(_AUGMENTATION, keep_ratio=False)
        img, boxes, classes, ignored = self._items[index]
        path = Path(self._image_root, img["file_name"])
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError(f"Could not read image: {path}")
        if pixels.shape[:2] != (img["height"], img["width"]):
            raise ValueError(f"The size of {path} differs from the annotation file")
        meta = {
            "img": pixels,
            "gt_bboxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
            "gt_bboxes_ignore": np.array(ignored, dtype=np.float32).reshape(-1, 4),
        }
        meta = self._pipeline(None, meta, (self._image_size, self._image_size))
        # Objects that the augmentation moved out of the image are gone.
        size = meta["gt_bboxes"][:, 2:] - meta["gt_bboxes"][:, :2]
        visible = (size > 1).all(axis=1)
        return {
            "img": torch.from_numpy(meta["img"].transpose(2, 0, 1)).float(),
            "gt_bboxes": meta["gt_bboxes"][visible].astype(np.float32),
            "gt_labels": np.array(classes, dtype=np.int64)[visible],
            "gt_bboxes_ignore": meta["gt_bboxes_ignore"].astype(np.float32),
        }


def _batches(dataset, job):
    """Yield the wanted number of batches, going through the images in a new order each time."""
    import torch

    count = job.max_iter * job.batch_size
    order = torch.cat([torch.randperm(len(dataset)) for _ in range(math.ceil(count / len(dataset)))])[:count]
    workers = min(4, os.cpu_count() or 1) if sys.platform == "linux" else 0
    return torch.utils.data.DataLoader(
        dataset, batch_size=job.batch_size, sampler=order.tolist(), num_workers=workers, collate_fn=_collate
    )


def _collate(samples):
    import torch

    batch = {name: [sample[name] for sample in samples] for name in samples[0]}
    batch["img"] = torch.stack(batch["img"])
    return batch


def _to_device(batch, device):
    return {**batch, "img": batch["img"].to(device)}


def load_detector(weights_path, threshold, device, config_path=None):
    import numpy as np
    import torch
    from detectron2.structures import Boxes, Instances

    from alchemydetect.third_party.nanodet import NanoDetPlus, Pipeline, warp_boxes

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = NanoDetPlus(checkpoint["width"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    size, num_classes = checkpoint["image_size"], checkpoint["num_classes"]
    pipeline = Pipeline({"normalize": _NORMALIZE}, keep_ratio=False)

    def detect(image_bgr):
        height, width = image_bgr.shape[:2]
        meta = pipeline(None, {"img": image_bgr}, (size, size))
        image = torch.from_numpy(meta["img"].transpose(2, 0, 1)).float()[None].to(device)
        with torch.no_grad():
            scores, distances = model(image).split([num_classes, 4 * (model.head.reg_max + 1)], dim=-1)
            boxes, classes = model.head.get_bboxes(scores, distances, {"img": image})[0]
        boxes = boxes.cpu().numpy().reshape(-1, 5)
        keep = boxes[:, 4] >= threshold
        corners = warp_boxes(boxes[keep, :4], np.linalg.inv(meta["warp_matrix"]), width, height)
        instances = Instances((height, width))
        instances.pred_boxes = Boxes(torch.from_numpy(np.asarray(corners, dtype=np.float32).reshape(-1, 4)))
        instances.scores = torch.from_numpy(boxes[keep, 4].astype(np.float32))
        instances.pred_classes = classes.cpu().reshape(-1)[torch.from_numpy(keep)].long()
        return instances

    return detect


def export_graph(weights_path):
    import torch

    from alchemydetect.third_party.nanodet import NanoDetPlus
    from alchemydetect.third_party.nanodet.head import distance2bbox

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    model = NanoDetPlus(checkpoint["width"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["state_dict"])
    head, size, num_classes = model.eval().head, checkpoint["image_size"], checkpoint["num_classes"]
    cells = [(math.ceil(size / stride), stride) for stride in head.strides]
    points = [head.get_single_level_center_priors(1, (n, n), stride, torch.float32, "cpu") for n, stride in cells]

    class Graph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("points", torch.cat(points, dim=1))

        def forward(self, image):
            # ``_forward_onnx`` of the head applies the sigmoid to the scores.
            scores, distances = self.model(image).split([num_classes, 4 * (head.reg_max + 1)], dim=-1)
            distances = head.distribution_project(distances) * self.points[..., 2, None]
            return distance2bbox(self.points[..., :2], distances, max_shape=(size, size)), scores

    spec = CandidateSpec(
        image_size=size,
        resize="warp",
        color="BGR",
        mean=tuple(_NORMALIZE[0]),
        std=tuple(_NORMALIZE[1]),
        nms_iou=0.6,
        max_detections=100,
    )
    return Graph(), spec, False
