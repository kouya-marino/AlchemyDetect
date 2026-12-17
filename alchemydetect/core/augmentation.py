"""Add changed copies of the training images, for small datasets.

The copies are made before the training starts, so they work the same for every model type, with
boxes and masks, and on tiles. What the training libraries change by themselves (all of them
mirror images from left to right) comes on top.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .dataset_filter import is_object


@dataclass(frozen=True)
class AugmentSettings:
    """``copies`` per image, each with a random choice of the allowed changes."""

    copies: int = 1
    quarter_turns: bool = False
    upside_down: bool = False
    light: float = 0.0  # largest change of brightness and contrast, as a share

    def changes_something(self):
        return self.copies > 0 and (self.quarter_turns or self.upside_down or self.light > 0)


def pick_changes(settings, rng):
    """Return (number of quarter turns to the left, upside down, contrast factor, brightness offset).

    Never returns "no change" if a turn or mirror is allowed but no change of light.
    """
    poses = [(0, False)]
    if settings.quarter_turns:
        poses += [(1, False), (2, False), (3, False)]
    if settings.upside_down:
        poses += [(turns, True) for turns, _ in poses]
    if len(poses) > 1 and not settings.light:
        poses = poses[1:]
    turns, mirrored = rng.choice(poses)
    contrast = 1 + rng.uniform(-settings.light, settings.light)
    brightness = 255 * rng.uniform(-settings.light, settings.light) / 2
    return turns, mirrored, contrast, brightness


def change_pixels(image, turns, mirrored, contrast, brightness):
    """Apply changes to an image array: mirror upside down first, then turn, then the light."""
    import numpy as np

    if mirrored:
        image = image[::-1]
    image = np.rot90(image, turns)
    if contrast != 1 or brightness:
        # Around the middle gray, so that a change of contrast does not change the brightness.
        image = np.clip((image.astype(np.float32) - 128) * contrast + 128 + brightness, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def change_point(x, y, width, height, turns, mirrored):
    """Move a point like ``change_pixels`` moves the image of this size."""
    if mirrored:
        y = height - y
    for _ in range(turns % 4):
        x, y, width, height = y, width - x, height, width
    return x, y


def change_annotation(ann, width, height, turns, mirrored):
    """Return a copy of a COCO annotation that fits the changed image."""
    x, y, w, h = ann["bbox"]
    ax, ay = change_point(x, y, width, height, turns, mirrored)
    bx, by = change_point(x + w, y + h, width, height, turns, mirrored)
    new = {**ann, "bbox": [min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay)]}
    segmentation = new.pop("segmentation", None)
    if segmentation and is_object(ann):  # the outline of an ignore region is not needed
        if isinstance(segmentation, dict):
            raise ValueError("Changed copies need masks stored as polygons, but this dataset has RLE masks")
        new["segmentation"] = [
            [v for p in zip(part[::2], part[1::2]) for v in change_point(*p, width, height, turns, mirrored)]
            for part in segmentation
        ]
    return new


def add_changed_copies(json_path, image_root, output_dir, settings, log_fn=print, should_stop=lambda: False, seed=0):
    """Write changed copies of every image, and a COCO file with the originals and the copies.

    Args:
        json_path: COCO JSON of the training images or tiles.
        image_root: Folder of the images.
        output_dir: New folder for the copies and the JSON.
        settings: AugmentSettings.
        log_fn: Called with progress messages.
        should_stop: Checked per image; return True to stop early.
        seed: The same seed gives the same copies.

    Returns:
        Path of the new JSON, or None if stopped. The originals are listed with their full path.
    """
    import cv2

    coco = json.loads(Path(json_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    images, annotations = [], []

    def add(file_name, width, height, anns):
        images.append({"id": len(images) + 1, "file_name": file_name, "width": width, "height": height})
        for ann in anns:
            annotations.append({**ann, "id": len(annotations) + 1, "image_id": len(images)})

    total = len(coco["images"])
    for number, img in enumerate(coco["images"], start=1):
        if should_stop():
            return None
        source = Path(image_root, img["file_name"]).resolve()
        width, height, anns = img["width"], img["height"], by_image.get(img["id"], [])
        add(str(source), width, height, anns)
        pixels = cv2.imread(str(source))
        if pixels is None:
            raise ValueError(f"Could not read image: {source}")
        if pixels.shape[:2] != (height, width):
            raise ValueError(f"The size of {source} differs from the annotation file")
        for copy in range(settings.copies):
            turns, mirrored, contrast, brightness = pick_changes(settings, rng)
            changed = change_pixels(pixels, turns, mirrored, contrast, brightness)
            path = output_dir / f"copy_{number:06d}_{copy:02d}.jpg"
            if not cv2.imwrite(str(path), changed, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write {path}")
            new = [change_annotation(ann, width, height, turns, mirrored) for ann in anns]
            add(str(path.resolve()), changed.shape[1], changed.shape[0], new)
        if number % 100 == 0:
            log_fn(f"Made changed copies of {number} of {total} images")
    log_fn(f"Training on {len(images)} images: {total} and {len(images) - total} changed copies")

    path = output_dir / "copies.json"
    path.write_text(json.dumps({**coco, "images": images, "annotations": annotations}), encoding="utf-8")
    return str(path)
