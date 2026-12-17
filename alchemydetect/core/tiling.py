"""Cut large images into tiles for training, and detect on tiles with the results merged back.

Resizing a large photo to the model's input size can make small objects too small to detect.
Tiles keep them larger. An object can be larger than a tile, so the whole image can be used as
well.

Only NumPy is needed to import this module; OpenCV and PyTorch are imported when used.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .dataset_filter import is_object

MODEL_INFO_FILENAME = "model_info.json"

# A cut-off object stays labelled in a tile if enough of it is visible, or if it fills much of the tile.
MIN_VISIBLE_SHARE = 0.3
MIN_TILE_SHARE = 0.1

# Detections of one class are the same object from this overlap on, measured as intersection
# over union inside the area that both tiles show.
SAME_OBJECT_IOU = 0.5

# A box this close to a tile border, in pixels, may be cut off there.
BORDER_MARGIN = 4


@dataclass(frozen=True)
class TileSettings:
    """How images are cut. ``overlap`` is a share of the tile size, from 0 to below 1."""

    size: int
    overlap: float = 0.2
    whole_image: bool = True


def write_model_info(model_dir, tiling=None):
    """Save the settings that inference needs next to the model."""
    info = {"backend": "detectron2", "tiling": asdict(tiling) if tiling else None}
    (Path(model_dir) / MODEL_INFO_FILENAME).write_text(json.dumps(info, indent=2), encoding="utf-8")


def read_tiling(model_dir):
    """Return the TileSettings a model was trained with, or None for a model without tiles."""
    path = Path(model_dir) / MODEL_INFO_FILENAME
    if not path.exists():
        return None
    tiling = json.loads(path.read_text(encoding="utf-8")).get("tiling")
    return TileSettings(**tiling) if tiling else None


def tile_windows(width, height, settings):
    """Return the tiles of an image as ``(x1, y1, x2, y2)``. Empty if the image fits in one tile."""
    if width <= settings.size and height <= settings.size:
        return []
    return [
        (x, y, min(x + settings.size, width), min(y + settings.size, height))
        for y in _tile_starts(height, settings)
        for x in _tile_starts(width, settings)
    ]


def _tile_starts(length, settings):
    """Evenly spaced tile positions with at least the wanted overlap, from edge to edge."""
    if length <= settings.size:
        return [0]
    step = max(1, int(settings.size * (1 - settings.overlap)))
    count = -(-(length - settings.size) // step) + 1
    return [round(i * (length - settings.size) / (count - 1)) for i in range(count)]


def cut_annotations(annotations, window):
    """Return copies of the annotations visible in a tile, in tile coordinates."""
    x1, y1, x2, y2 = window
    cut = []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        left, top, right, bottom = max(x, x1), max(y, y1), min(x + w, x2), min(y + h, y2)
        if right <= left or bottom <= top:
            continue
        visible = (right - left) * (bottom - top)
        if visible < MIN_VISIBLE_SHARE * w * h and visible < MIN_TILE_SHARE * (x2 - x1) * (y2 - y1):
            continue
        new = {**ann, "bbox": [left - x1, top - y1, right - left, bottom - top], "area": visible}
        if ann.get("segmentation"):
            if isinstance(ann["segmentation"], dict):
                raise ValueError("Tiles need masks stored as polygons, but this dataset has RLE masks")
            polygons = [_clip_polygon(polygon, window) for polygon in ann["segmentation"]]
            new["segmentation"] = [polygon for polygon in polygons if len(polygon) >= 6]
            if not new["segmentation"]:
                continue
        cut.append(new)
    return cut


def _clip_polygon(polygon, window):
    """Clip a flat x, y polygon to a tile and move it to tile coordinates (Sutherland-Hodgman)."""
    points = list(zip(polygon[::2], polygon[1::2]))
    for axis, limit, sign in ((0, window[0], 1), (0, window[2], -1), (1, window[1], 1), (1, window[3], -1)):
        clipped = []
        for i, point in enumerate(points):
            previous = points[i - 1]
            inside, was_inside = sign * (point[axis] - limit) >= 0, sign * (previous[axis] - limit) >= 0
            if inside != was_inside:
                share = (limit - previous[axis]) / (point[axis] - previous[axis])
                clipped.append(tuple(a + share * (b - a) for a, b in zip(previous, point)))
            if inside:
                clipped.append(point)
        points = clipped
    return [value for x, y in points for value in (x - window[0], y - window[1])]


def cut_dataset(json_path, image_root, output_dir, settings, log_fn=print, should_stop=lambda: False):
    """Write a COCO dataset with the tiles of every image.

    Args:
        json_path: COCO JSON of the whole images.
        image_root: Folder of the whole images.
        output_dir: Folder for the tile images and ``tiles.json``.
        settings: TileSettings.
        log_fn: Called with progress messages.
        should_stop: Checked per image; return True to stop early.

    Returns:
        Path of the new JSON, or None if stopped. Whole images are listed with their full path,
        so they are not copied.
    """
    import cv2

    coco = json.loads(Path(json_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("tile_*.jpg"):
        old.unlink()
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    images, annotations, with_objects = [], [], 0

    def add(file_name, width, height, anns):
        nonlocal with_objects
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        for ann in anns:
            annotations.append({**ann, "id": len(annotations) + 1, "image_id": image_id})
        with_objects += any(is_object(ann) for ann in anns)

    for number, img in enumerate(coco["images"], start=1):
        if should_stop():
            return None
        anns = by_image.get(img["id"], [])
        source = Path(image_root, img["file_name"]).resolve()
        windows = tile_windows(img["width"], img["height"], settings)
        if settings.whole_image or not windows:
            add(str(source), img["width"], img["height"], anns)
        if windows:
            pixels = cv2.imread(str(source))
            if pixels is None:
                raise ValueError(f"Could not read image: {source}")
            if pixels.shape[:2] != (img["height"], img["width"]):
                raise ValueError(f"The size of {source} differs from the annotation file")
            for index, (x1, y1, x2, y2) in enumerate(windows):
                path = output_dir / f"tile_{number:06d}_{index:03d}.jpg"
                if not cv2.imwrite(str(path), pixels[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not write {path}")
                add(str(path.resolve()), x2 - x1, y2 - y1, cut_annotations(anns, (x1, y1, x2, y2)))
        if number % 20 == 0:
            log_fn(f"Cut {number} of {len(coco['images'])} images into tiles")
    log_fn(f"Training on {len(images)} images including tiles, {with_objects} of them with objects")

    path = output_dir / "tiles.json"
    tiles = {"images": images, "annotations": annotations, "categories": coco["categories"]}
    path.write_text(json.dumps(tiles), encoding="utf-8")
    return str(path)


def detect_on_tiles(detect, image, settings):
    """Run ``detect`` on the tiles of an image and merge the results.

    Args:
        detect: Function from an image array to Detectron2 ``Instances`` on the CPU.
        image: Image as a height x width x channels array.
        settings: TileSettings.

    Returns:
        ``Instances`` in the coordinates of the whole image.
    """
    import torch
    from detectron2.structures import Boxes, Instances

    height, width = image.shape[:2]
    windows = tile_windows(width, height, settings)
    if not windows:
        return detect(image)
    if settings.whole_image:
        windows = [(0, 0, width, height), *windows]

    boxes, scores, classes, masks, sources = [], [], [], [], []
    for x1, y1, x2, y2 in windows:
        found = detect(np.ascontiguousarray(image[y1:y2, x1:x2]))
        boxes.append(found.pred_boxes.tensor.numpy() + np.array([x1, y1, x1, y1], dtype=np.float32))
        scores.append(found.scores.numpy())
        classes.append(found.pred_classes.numpy())
        sources.extend([(x1, y1, x2, y2)] * len(found))
        if found.has("pred_masks"):
            masks.extend(((x1, y1, x2, y2), mask) for mask in found.pred_masks.numpy())
    boxes, scores, classes = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)

    merged_boxes, groups = merge_detections(boxes, scores, classes, sources, (width, height))
    best = [group[0] for group in groups]
    result = Instances((height, width))
    result.pred_boxes = Boxes(torch.from_numpy(merged_boxes))
    result.scores = torch.from_numpy(scores[best])
    result.pred_classes = torch.from_numpy(classes[best])
    if len(masks) == len(boxes) and masks:
        full = np.zeros((len(groups), height, width), dtype=bool)
        for target, group in zip(full, groups):
            for index in group:
                (x1, y1, x2, y2), mask = masks[index]
                target[y1:y2, x1:x2] |= mask.astype(bool)
        result.pred_masks = torch.from_numpy(full)
    return result


def merge_detections(boxes, scores, classes, windows, image_size):
    """Join detections of the same object from different tiles.

    A complete box wins over boxes cut off at a tile border. If an object was only seen in
    parts, the result is a box around the parts.

    Args:
        boxes: N x 4 array of x1, y1, x2, y2 in the whole image.
        scores: N scores.
        classes: N class indices.
        windows: N tiles ``(x1, y1, x2, y2)`` that the detections come from.
        image_size: (width, height) of the whole image.

    Returns:
        (boxes, groups): float32 array of merged boxes, and per box the indices it was made from,
        best score first. Sorted by score.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    windows = np.asarray(windows, dtype=np.float32).reshape(-1, 4)
    scores, classes = np.asarray(scores), np.asarray(classes)
    image = np.array([0, 0, *image_size], dtype=np.float32)
    cut_off = ((np.abs(boxes - windows) <= BORDER_MARGIN) & (np.abs(windows - image) > 0)).any(axis=1)

    free = np.ones(len(boxes), dtype=bool)
    merged, groups = [], []
    for seed in np.lexsort((-scores, cut_off)):  # complete boxes first, then by score
        if not free[seed]:
            continue
        free[seed] = False
        group, to_check = [seed], [seed]
        while to_check:
            current = to_check.pop()
            candidates = np.flatnonzero(free & (classes == classes[seed]))
            found = candidates[_same_object(boxes, windows, current, candidates)]
            free[found] = False
            group.extend(found)
            if cut_off[seed]:  # follow an object from tile to tile
                to_check.extend(found)
        parts = boxes[group] if cut_off[seed] else boxes[[seed]]
        merged.append(np.concatenate([parts[:, :2].min(axis=0), parts[:, 2:].max(axis=0)]))
        groups.append(sorted(map(int, group), key=lambda index: -scores[index]))

    order = sorted(range(len(groups)), key=lambda g: -scores[groups[g][0]])
    return np.array([merged[g] for g in order], dtype=np.float32).reshape(-1, 4), [groups[g] for g in order]


def _same_object(boxes, windows, index, others):
    """Whether detections agree with detection ``index`` in the area that both tiles show."""
    top_left = np.maximum(windows[index, :2], windows[others, :2])
    bottom_right = np.minimum(windows[index, 2:], windows[others, 2:])

    def area(start, end):
        return np.prod(np.maximum(end - start, 0), axis=1)

    a1, a2 = np.maximum(boxes[index, :2], top_left), np.minimum(boxes[index, 2:], bottom_right)
    b1, b2 = np.maximum(boxes[others, :2], top_left), np.minimum(boxes[others, 2:], bottom_right)
    inter = area(np.maximum(a1, b1), np.minimum(a2, b2))
    union = area(a1, a2) + area(b1, b2) - inter
    return inter >= SAME_OBJECT_IOU * np.maximum(union, 1e-6)
