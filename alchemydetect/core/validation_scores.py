"""Score detections against the labels of a validation set.

Works on plain COCO data, so it does not depend on the model or the training framework, and
the predictions of several folds can be joined and scored together.

Two kinds of scores:
- Per class: how many objects were found, missed, or reported where there is none. These use
  one score threshold, like a real run in the Inference tab.
- Average precision (AP): the usual COCO score over all thresholds, to compare models.
"""

import contextlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

from alchemydetect.core.dataset_filter import is_object
from alchemydetect.core.verdict import count_errors, threshold_options

SCORES_FILENAME = "validation_scores.json"
PREDICTIONS_FILENAME = "validation_predictions.json"
REPORT_THRESHOLD = 0.5
MATCH_IOU = 0.5

# Detections below this score are never reported, so that the scores of all backends can be compared.
MIN_SCORE = 0.05


def score_predictions(ground_truth, predictions, threshold=REPORT_THRESHOLD, match_iou=MATCH_IOU, ng_classes=None):
    """Compare predictions with the labels.

    Args:
        ground_truth: COCO dict with the labels.
        predictions: List of dicts with ``image_id``, ``category_id``, ``bbox`` (x, y, width,
            height) and ``score``. Include low scores, AP needs them.
        threshold: Detections below this score do not count, except for AP.
        match_iou: Overlap (intersection over union) needed to count an object as found.
        ng_classes: Names of the classes that make an image NG, to score the verdict per image.

    Returns:
        JSON-serializable dict with ``classes``, ``total``, ``images``, ``verdict`` and the
        settings used.
        Precision, recall and AP are None where they are undefined, for example the recall of a
        class without any labelled object.
    """
    objects, ignore_regions = defaultdict(list), defaultdict(list)
    for ann in ground_truth["annotations"]:
        (objects if is_object(ann) else ignore_regions)[ann["image_id"]].append(ann)
    detections = defaultdict(list)
    for pred in predictions:
        if pred["score"] >= threshold:
            detections[pred["image_id"]].append(pred)

    counts = {cat["id"]: {"found": 0, "missed": 0, "false": 0} for cat in ground_truth["categories"]}
    images = {"with_objects": 0, "missed": 0, "without_objects": 0, "false_alarms": 0}
    for img in ground_truth["images"]:
        labels = objects[img["id"]]
        counted = _match_image(labels, detections[img["id"]], ignore_regions[img["id"]], match_iou, counts)
        if labels:
            images["with_objects"] += 1
            images["missed"] += not counted
        else:
            images["without_objects"] += 1
            images["false_alarms"] += bool(counted)

    average_precision = _average_precision(ground_truth, predictions)
    classes = []
    for cat in sorted(ground_truth["categories"], key=lambda c: c["id"]):
        classes.append({"name": cat["name"], **_rates(counts[cat["id"]]), **average_precision["classes"][cat["id"]]})
    total = {key: sum(c[key] for c in counts.values()) for key in ("found", "missed", "false")}
    return {
        "threshold": threshold,
        "match_iou": match_iou,
        "classes": classes,
        "total": {**_rates(total), **average_precision["total"]},
        "images": images,
        "verdict": _score_verdict(ground_truth, predictions, ignore_regions, ng_classes, threshold),
    }


def format_scores(report):
    """Format a report from ``score_predictions`` as lines for the log."""
    width = max([len(c["name"]) for c in report["classes"]] + [len("All classes")])
    lines = [
        f"--- Validation scores (score threshold {report['threshold']:g}) ---",
        f"  {'Class':<{width}}  Found  Missed  False  Precision  Recall   AP50     AP",
    ]
    for row in [*report["classes"], {"name": "All classes", **report["total"]}]:
        lines.append(
            f"  {row['name']:<{width}}  {row['found']:>5}  {row['missed']:>6}  {row['false']:>5}  "
            f"{_percent(row['precision']):>9}  {_percent(row['recall']):>6}  "
            f"{_percent(row['ap50']):>5}  {_percent(row['ap']):>5}"
        )
    images = report["images"]
    lines.append(f"  Images with objects where nothing was detected: {images['missed']} of {images['with_objects']}")
    lines.append(
        f"  Images without objects where something was detected: "
        f"{images['false_alarms']} of {images['without_objects']}"
    )
    verdict = report["verdict"]
    if verdict:
        lines.append(f"--- NG / OK verdict per image (NG classes: {', '.join(verdict['ng_classes'])}) ---")
        lines.append(_verdict_line(verdict, {**verdict, "threshold": report["threshold"]}))
        if verdict["options"]:
            lines.append("  Best choices on these images, fewest missed NG images first:")
            lines += [_verdict_line(verdict, option) for option in verdict["options"]]
            lines.append(f"  Suggested threshold: {verdict['suggested_threshold']:.2f}")
        else:
            lines.append("  A threshold can only be suggested from both NG and OK validation images")
    return lines


def _verdict_line(verdict, errors):
    return (
        f"  Threshold {errors['threshold']:.2f}: missed NG {errors['missed_ng']} of {verdict['ng_images']}, "
        f"false alarms {errors['false_alarms']} of {verdict['ok_images']}"
    )


def _score_verdict(ground_truth, predictions, ignore_regions, ng_classes, threshold):
    """Score the NG / OK verdict per image, or return None without NG classes."""
    if not ng_classes:
        return None
    ng_ids = {cat["id"] for cat in ground_truth["categories"] if cat["name"] in ng_classes}
    ng_images = {
        ann["image_id"] for ann in ground_truth["annotations"] if ann["category_id"] in ng_ids and is_object(ann)
    }
    best = {img["id"]: 0.0 for img in ground_truth["images"]}
    for pred in predictions:
        if pred["category_id"] in ng_ids and not _ignored(pred, ignore_regions[pred["image_id"]]):
            best[pred["image_id"]] = max(best[pred["image_id"]], pred["score"])
    ng_scores = [score for image_id, score in best.items() if image_id in ng_images]
    ok_scores = [score for image_id, score in best.items() if image_id not in ng_images]
    missed, false_alarms = count_errors(ng_scores, ok_scores, threshold)
    options = threshold_options(ng_scores, ok_scores)
    return {
        "ng_classes": list(ng_classes),
        "ng_images": len(ng_scores),
        "ok_images": len(ok_scores),
        "missed_ng": missed,
        "false_alarms": false_alarms,
        "options": options,
        "suggested_threshold": options[0]["threshold"] if options else None,
    }


def save_validation(output_dir, ground_truth, predictions, report):
    """Save the report, and the predictions as a COCO file with the image ids of the labels."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / SCORES_FILENAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    coco = {
        "images": ground_truth["images"],
        "categories": ground_truth["categories"],
        "annotations": [
            {"id": i, "iscrowd": 0, "area": pred["bbox"][2] * pred["bbox"][3], **pred}
            for i, pred in enumerate(predictions, start=1)
        ],
    }
    (output_dir / PREDICTIONS_FILENAME).write_text(json.dumps(coco), encoding="utf-8")


def _match_image(labels, detections, ignore_regions, match_iou, counts):
    """Match the detections of one image, best score first, and add to ``counts``.

    Returns:
        Number of detections that count, so without those inside an ignore region.
    """
    open_labels, counted = list(labels), 0
    for det in sorted(detections, key=lambda d: -d["score"]):
        same_class = [label for label in open_labels if label["category_id"] == det["category_id"]]
        best = max(same_class, key=lambda label: _iou(det["bbox"], label["bbox"]), default=None)
        if best is not None and _iou(det["bbox"], best["bbox"]) >= match_iou:
            open_labels.remove(best)
            counts[det["category_id"]]["found"] += 1
        elif _ignored(det, ignore_regions):
            continue
        else:
            counts[det["category_id"]]["false"] += 1
        counted += 1
    for label in open_labels:
        counts[label["category_id"]]["missed"] += 1
    return counted


def _intersection(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0)


def _iou(a, b):
    inter = _intersection(a, b)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _ignored(detection, ignore_regions):
    return any(_covered(detection["bbox"], region["bbox"]) >= 0.5 for region in ignore_regions)


def _covered(box, region):
    """Share of ``box`` that lies inside ``region``."""
    area = box[2] * box[3]
    return _intersection(box, region) / area if area > 0 else 0.0


def _rates(counts):
    found, missed, false = counts["found"], counts["missed"], counts["false"]
    return {
        **counts,
        "precision": found / (found + false) if found + false else None,
        "recall": found / (found + missed) if found + missed else None,
    }


def _average_precision(ground_truth, predictions):
    """COCO average precision for boxes, overall and per class. None for classes without objects."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    labels = COCO()
    labels.dataset = {
        "images": ground_truth["images"],
        "categories": ground_truth["categories"],
        "annotations": [
            {**ann, "id": i, "iscrowd": int(not is_object(ann)), "area": ann["bbox"][2] * ann["bbox"][3]}
            for i, ann in enumerate(ground_truth["annotations"], start=1)
        ],
    }
    results = {cat["id"]: {"ap": None, "ap50": None} for cat in ground_truth["categories"]}
    with contextlib.redirect_stdout(io.StringIO()):
        labels.createIndex()
        detections = COCO()
        detections.dataset = {
            "images": ground_truth["images"],
            "categories": ground_truth["categories"],
            "annotations": [
                {**pred, "id": i, "iscrowd": 0, "area": pred["bbox"][2] * pred["bbox"][3]}
                for i, pred in enumerate(predictions, start=1)
            ],
        }
        detections.createIndex()
        evaluation = COCOeval(labels, detections, "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
    precision = evaluation.eval["precision"]  # IoU, recall, class, area, max detections
    for index, cat_id in enumerate(evaluation.params.catIds):
        results[cat_id] = {"ap": _mean(precision[:, :, index, 0, -1]), "ap50": _mean(precision[0, :, index, 0, -1])}
    return {
        "classes": results,
        "total": {"ap": _mean(precision[:, :, :, 0, -1]), "ap50": _mean(precision[0, :, :, 0, -1])},
    }


def _mean(values):
    """Mean of the valid entries; pycocotools marks missing ones with -1."""
    values = values[values > -1]
    return float(values.mean()) if values.size else None


def _percent(value):
    return "-" if value is None or math.isnan(value) else f"{value * 100:.1f}%"
