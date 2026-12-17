"""Write detection results to a COCO JSON or CSV file.

The COCO file is a complete object (images, categories, annotations with a score), so it can
be opened in annotation tools and compared with the original labels.

Detection runs on the image as ``cv2.imread`` returns it, with the EXIF rotation applied.
Annotation files use the stored pixels, so boxes and masks are converted back to the stored
orientation here, and the stored width and height are written.
"""

import csv
import json
from pathlib import Path

import numpy as np

from .verdict import ng_detections

EXIF_ORIENTATION_TAG = 274
CSV_COLUMNS = ["file_name", "width", "height", "class", "score", "x1", "y1", "x2", "y2"]


class PredictionSaveError(Exception):
    """The results cannot be saved; the message is meant for the user."""


def read_stored_size(image_path):
    """Return ``(width, height, orientation)`` of an image file, as stored on disk.

    ``orientation`` is the EXIF orientation that ``cv2.imread`` applied, or 1 for none.
    """
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG, 1)
        is_jpeg = image.format in ("JPEG", "MPO")
    if orientation not in range(2, 9) or not (is_jpeg or _opencv_rotates(image_path)):
        orientation = 1
    return width, height, orientation


def _opencv_rotates(image_path):
    """Whether OpenCV applies the EXIF orientation of this file; it ignores it for WebP."""
    import cv2

    stored = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return not np.array_equal(cv2.imread(str(image_path)), stored)


def box_to_stored(box, width, height, orientation):
    """Convert an x1, y1, x2, y2 box from the displayed to the stored orientation.

    Args:
        box: Corners in the displayed (EXIF-rotated) image.
        width, height: Size of the stored image.
        orientation: EXIF orientation, 1 to 8.
    """

    def to_stored(x, y):
        return {
            1: (x, y),
            2: (width - x, y),
            3: (width - x, height - y),
            4: (x, height - y),
            5: (y, x),
            6: (y, height - x),
            7: (width - y, height - x),
            8: (width - y, x),
        }[orientation]

    ax, ay = to_stored(box[0], box[1])
    bx, by = to_stored(box[2], box[3])
    return [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]


def mask_to_stored(mask, orientation):
    """Convert a 2D mask from the displayed to the stored orientation."""
    return {
        1: lambda m: m,
        2: np.fliplr,
        3: lambda m: np.rot90(m, 2),
        4: np.flipud,
        5: np.transpose,
        6: np.rot90,
        7: lambda m: np.rot90(m, 2).T,
        8: lambda m: np.rot90(m, -1),
    }[orientation](mask)


def encode_mask(mask):
    """Encode a 2D mask as a COCO segmentation, or None if the mask is empty.

    A mask with a single outline becomes one polygon, which stays editable in annotation
    tools. Anything else (holes, several parts, lines) becomes RLE.
    """
    import cv2

    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    if not mask.any():
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 1 and cv2.contourArea(contours[0]) > 0:
        # Contours run through pixel centers, COCO coordinates start at the pixel corner.
        return [[float(v) + 0.5 for v in contours[0].reshape(-1)]]

    from pycocotools import mask as mask_util

    rle = mask_util.encode(np.asfortranarray(mask))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def build_predictions(results, class_names=None, model="", threshold=None, ng_classes=None, inner_boxes_removed=False):
    """Build a COCO dict from the results of one run.

    Args:
        results: Iterable of ``(image_path, instances, ...)``; further items are ignored.
            Images without detections are kept, with no annotations.
        class_names: All model classes in class index order. Missing names become "class_<index>".
        model: Model file name, stored for reference.
        threshold: Score threshold used for the run, stored for reference.
        ng_classes: Names of the classes that make an image NG. Each image then gets a ``verdict``.
        inner_boxes_removed: Whether boxes inside stronger ones were removed, stored for reference.

    Raises:
        PredictionSaveError: if two images share a file name, or an image changed or
            disappeared since the run.
    """
    results = [(Path(result[0]), result[1]) for result in results]
    _check_unique_names([path for path, _ in results])

    images, annotations = [], []
    num_classes = len(class_names or [])
    for image_id, (path, instances) in enumerate(results, start=1):
        width, height, orientation = _read_matching_size(path, instances.image_size)
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})

        boxes = instances.pred_boxes.tensor.cpu().numpy().tolist()
        scores = instances.scores.cpu().numpy().tolist()
        classes = instances.pred_classes.cpu().numpy().tolist()
        for i, (box, score, class_index) in enumerate(zip(boxes, scores, classes)):
            num_classes = max(num_classes, class_index + 1)
            x1, y1, x2, y2 = box_to_stored(box, width, height, orientation)
            annotation = {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": class_index + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "score": score,
            }
            if instances.has("pred_masks"):
                mask = mask_to_stored(instances.pred_masks[i].cpu().numpy(), orientation)
                segmentation = encode_mask(mask)
                if segmentation is not None:
                    annotation["segmentation"] = segmentation
                    annotation["area"] = float(np.count_nonzero(mask))
            annotations.append(annotation)

    names = list(class_names or [])
    names += [f"class_{i}" for i in range(len(names), num_classes)]
    if ng_classes:
        found = {image["id"]: ([], []) for image in images}
        for annotation in annotations:
            found[annotation["image_id"]][0].append(names[annotation["category_id"] - 1])
            found[annotation["image_id"]][1].append(annotation["score"])
        for image in images:
            image["verdict"] = "NG" if ng_detections(*found[image["id"]], ng_classes, threshold or 0) else "OK"
    info = {"description": "AlchemyDetect predictions", "model": model}
    if threshold is not None:
        info["score_threshold"] = threshold
    if ng_classes:
        info["ng_classes"] = list(ng_classes)
    if inner_boxes_removed:
        info["inner_boxes_removed"] = True
    return {
        "info": info,
        "images": images,
        "categories": [{"id": i, "name": name} for i, name in enumerate(names, start=1)],
        "annotations": annotations,
    }


def write_predictions(predictions, output_path):
    """Write a dict from ``build_predictions`` as CSV (``.csv``) or COCO JSON (any other suffix)."""
    output_path = Path(output_path)
    if output_path.suffix.lower() == ".csv":
        _write_csv(predictions, output_path)
    else:
        output_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")


def _write_csv(predictions, output_path):
    """One row per detection. An image without detections gets one row with empty columns."""
    names = {category["id"]: category["name"] for category in predictions["categories"]}
    by_image = {}
    for annotation in predictions["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        verdicts = any("verdict" in image for image in predictions["images"])
        writer.writerow(CSV_COLUMNS + ["verdict"] * verdicts)
        for image in predictions["images"]:
            start = [image["file_name"], image["width"], image["height"]]
            end = [image["verdict"]] if verdicts else []
            for annotation in by_image.get(image["id"], []):
                x, y, w, h = annotation["bbox"]
                writer.writerow(
                    start + [names[annotation["category_id"]], annotation["score"], x, y, x + w, y + h] + end
                )
            if image["id"] not in by_image:
                writer.writerow(start + [""] * (len(CSV_COLUMNS) - len(start)) + end)


def _check_unique_names(paths):
    seen = {}
    for path in paths:
        if path.name in seen:
            raise PredictionSaveError(
                "Two images have the same file name, so their predictions could be mixed up:\n"
                f"{seen[path.name]}\n{path}"
            )
        seen[path.name] = path


def _read_matching_size(path, detected_size):
    """Stored size and orientation, checked against the (height, width) detection ran on."""
    try:
        width, height, orientation = read_stored_size(path)
    except OSError as e:
        raise PredictionSaveError(f"Could not read the image again:\n{path}\n{e}") from e

    displayed = (width, height) if orientation >= 5 else (height, width)
    if tuple(detected_size) != displayed:
        raise PredictionSaveError(f"The image size changed since detection, please run it again:\n{path}")
    return width, height, orientation
