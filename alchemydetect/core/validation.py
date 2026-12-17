"""Run a trained model on the validation images and score it, for every backend."""

import json
import logging
from pathlib import Path

from .model_info import update_model_info
from .tiling import detect_on_tiles
from .validation_scores import format_scores, save_validation, score_predictions

logger = logging.getLogger("alchemydetect.validation")


def validate(detect, job, stop_requested=lambda: False):
    """Detect on the validation images of a job, then log and save the scores.

    Args:
        detect: Function from a BGR image to Instances, see ``alchemydetect.core.backends``.
        job: TrainJob with validation data.
        stop_requested: Checked per image; return True to skip the rest.

    Returns:
        The report from ``score_predictions``, or None if stopped.
    """
    import cv2

    truth = json.loads(Path(job.val_json).read_text(encoding="utf-8"))
    category_ids = sorted(cat["id"] for cat in truth["categories"])  # the order of the class indices
    logger.info("Detecting on %d validation images%s...", len(truth["images"]), " in tiles" if job.tiling else "")
    predictions = []
    for img in truth["images"]:
        if stop_requested():
            logger.info("Validation skipped")
            return None
        path = Path(job.val_images, img["file_name"])
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        if image.shape[:2] != (img["height"], img["width"]):
            raise ValueError(f"The size of {path} differs from the annotation file")
        instances = detect_on_tiles(detect, image, job.tiling) if job.tiling else detect(image)
        predictions += _to_coco(instances, img["id"], category_ids)

    report = score_predictions(truth, predictions, ng_classes=job.ng_classes)
    if report["verdict"]:
        update_model_info(job.output_dir, suggested_threshold=report["verdict"]["suggested_threshold"])
    save_validation(job.output_dir, truth, predictions, report)
    for line in format_scores(report):
        logger.info(line)
    return report


def _to_coco(instances, image_id, category_ids):
    boxes, scores, classes = instances.pred_boxes.tensor, instances.scores, instances.pred_classes
    return [
        {"image_id": image_id, "category_id": category_ids[cls], "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score}
        for (x1, y1, x2, y2), score, cls in zip(boxes.tolist(), scores.tolist(), classes.tolist())
    ]
