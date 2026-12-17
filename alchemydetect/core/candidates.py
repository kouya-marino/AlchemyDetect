"""Run exported RF-DETR, YOLO and NanoDet models without their training packages.

All of them are exported with the same outputs, the candidates:

- ``boxes``: 1 x N x 4, corners in pixels of the model input
- ``scores``: 1 x N x classes
- only with masks: ``masks`` (1 x N x height x width, values above 0 are inside), or
  ``mask_weights`` (1 x N x M) and ``mask_parts`` (1 x M x height x width) that are combined here

A ``CandidateSpec`` is saved with the exported model. It says how to prepare an image, and how to
get from the candidates to detections.
"""

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

MAX_CANDIDATES = 30000


@dataclass(frozen=True)
class CandidateSpec:
    """How to use an exported model.

    ``resize`` is one of: ``stretch`` (smooth, to a square), ``warp`` (NanoDet's way to stretch),
    ``pad_corner`` and ``pad_center`` (keep the proportions and fill the rest with gray), and
    ``pad_corner_smooth``.
    """

    image_size: int
    resize: str
    color: str  # "RGB" or "BGR"
    mean: tuple = (0.0, 0.0, 0.0)  # in the order of ``color``, for values from 0 to 255
    std: tuple = (1.0, 1.0, 1.0)
    nms_iou: Optional[float] = None  # None if the model gives no duplicates
    several_classes: bool = True  # whether one candidate can become detections of several classes
    max_detections: int = 300

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**{**values, "mean": tuple(values["mean"]), "std": tuple(values["std"])})


def prepare(image_bgr, spec):
    """Return (input array 1 x 3 x size x size, (scale x, scale y, left, top))."""
    import cv2

    size = spec.image_size
    height, width = image_bgr.shape[:2]
    if spec.resize == "stretch":
        placed, place = _smooth(image_bgr, size, size), (size / width, size / height, 0, 0)
    elif spec.resize == "warp":
        place = (size / width, size / height, 0, 0)
        placed = cv2.warpPerspective(image_bgr, np.diag([place[0], place[1], 1.0]), dsize=(size, size))
    else:
        scale = min(size / height, size / width)
        fit = round if spec.resize == "pad_center" else int
        new_width, new_height = max(fit(width * scale), 1), max(fit(height * scale), 1)
        if spec.resize == "pad_corner_smooth":
            small = _smooth(image_bgr, new_width, new_height)
        else:
            small = cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        left, top = 0, 0
        if spec.resize == "pad_center":
            left, top = round((size - new_width) / 2 - 0.1), round((size - new_height) / 2 - 0.1)
        placed = np.full((size, size, 3), 114, dtype=np.uint8)
        placed[top : top + new_height, left : left + new_width] = small
        place = (scale, scale, left, top)
    if spec.color == "RGB":
        placed = placed[:, :, ::-1]
    values = (placed.astype(np.float32) - np.float32(spec.mean)) / np.float32(spec.std)
    return np.ascontiguousarray(values.transpose(2, 0, 1)[None]), place


def _smooth(image, width, height):
    """Resize with all source pixels counting, which matters when making an image much smaller."""
    from PIL import Image

    return np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize((width, height), Image.Resampling.BILINEAR))


def in_image(boxes):
    """Which boxes cover at least one pixel, after cutting them back to the image.

    Models sometimes detect something in the gray padding. At the border of the image, only a
    sliver of such a box is left. Works with NumPy arrays and tensors.
    """
    return (boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)


def decode(outputs, spec, place, image_size, threshold):
    """Turn the outputs of an exported model into Detectron2 ``Instances``.

    Args:
        outputs: Dict with the output arrays by name.
        spec: CandidateSpec.
        place: Second result of ``prepare``.
        image_size: (height, width) of the original image.
        threshold: Lowest score to keep.
    """
    import torch
    from detectron2.structures import Boxes, Instances
    from torchvision.ops import batched_nms

    all_scores = np.asarray(outputs["scores"][0], dtype=np.float32)
    if spec.several_classes:
        index, classes = np.nonzero(all_scores >= threshold)
    else:
        classes = all_scores.argmax(axis=1)
        index = np.flatnonzero(all_scores[np.arange(len(classes)), classes] >= threshold)
        classes = classes[index]
    scores = all_scores[index, classes]
    order = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
    index, classes, scores = index[order], classes[order], scores[order]
    boxes = np.asarray(outputs["boxes"][0], dtype=np.float32)[index]
    if spec.nms_iou is not None and len(boxes):
        shifted = torch.from_numpy(boxes - min(boxes.min(), 0))  # classes are kept apart by positive offsets
        keep = batched_nms(shifted, torch.from_numpy(scores), torch.from_numpy(classes), spec.nms_iou).numpy()
        index, classes, scores, boxes = index[keep], classes[keep], scores[keep], boxes[keep]
    limit = spec.max_detections
    index, classes, scores, boxes = index[:limit], classes[:limit], scores[:limit], boxes[:limit]

    height, width = image_size
    scale_x, scale_y, left, top = place
    boxes = (boxes - np.float32([left, top, left, top])) / np.float32([scale_x, scale_y, scale_x, scale_y])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    visible = in_image(boxes)
    index, classes, scores, boxes = index[visible], classes[visible], scores[visible], boxes[visible]

    instances = Instances((height, width))
    instances.pred_boxes = Boxes(torch.from_numpy(boxes))
    instances.scores = torch.from_numpy(scores)
    instances.pred_classes = torch.from_numpy(classes.astype(np.int64))
    if "masks" in outputs:
        small = np.asarray(outputs["masks"][0], dtype=np.float32)[index]
        instances.pred_masks = torch.from_numpy(_masks(small, spec, place, (height, width)))
    elif "mask_weights" in outputs:
        parts = np.asarray(outputs["mask_parts"][0], dtype=np.float32)
        weights = np.asarray(outputs["mask_weights"][0], dtype=np.float32)[index]
        small = np.tensordot(weights, parts, axes=1)
        instances.pred_masks = torch.from_numpy(_masks(small, spec, place, (height, width), boxes))
    return instances


def _masks(small, spec, place, image_size, boxes=None):
    """Resize masks to the image. With ``boxes``, nothing outside of its box belongs to a mask."""
    import cv2

    height, width = image_size
    scale_x, scale_y, left, top = place
    masks = np.zeros((len(small), height, width), dtype=bool)
    for i, values in enumerate(small):
        if spec.resize.startswith("pad"):
            values = cv2.resize(values, (spec.image_size, spec.image_size), interpolation=cv2.INTER_LINEAR)
            values = values[top : top + round(height * scale_y), left : left + round(width * scale_x)]
        mask = cv2.resize(values, (width, height), interpolation=cv2.INTER_LINEAR) > 0
        if boxes is None:
            masks[i] = mask
        else:
            x1, y1, x2, y2 = (int(round(v)) for v in boxes[i].tolist())
            masks[i, y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return masks


def output_names(with_masks):
    """Output names for ``with_masks``: False, "whole" (``masks``) or "parts"."""
    return ["boxes", "scores", *{False: [], "whole": ["masks"], "parts": ["mask_weights", "mask_parts"]}[with_masks]]
