"""Run a model on the validation images and score it, for every backend."""

import json
import logging
from pathlib import Path
from typing import NamedTuple

from .model_info import update_model_info
from .tiling import detect_on_tiles
from .validation_scores import format_scores, save_validation, score_predictions

logger = logging.getLogger("alchemydetect.validation")


class ScoredModel(NamedTuple):
    """The validation result of one model."""

    report: dict
    ground_truth: dict
    predictions: list


def score_model(detect, job, stop_if_requested=lambda: None):
    """Detect on the validation images of a job and score the result.

    Args:
        detect: Function from a BGR image to Instances, see ``alchemydetect.core.backends``.
        job: TrainJob with validation data.
        stop_if_requested: Called per image; may raise to end the training process.
    """
    import cv2

    truth = json.loads(Path(job.val_json).read_text(encoding="utf-8"))
    category_ids = sorted(cat["id"] for cat in truth["categories"])  # the order of the class indices
    predictions = []
    for img in truth["images"]:
        stop_if_requested()
        path = Path(job.val_images, img["file_name"])
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        if image.shape[:2] != (img["height"], img["width"]):
            raise ValueError(f"The size of {path} differs from the annotation file")
        instances = detect_on_tiles(detect, image, job.tiling) if job.tiling else detect(image)
        predictions += _to_coco(instances, img["id"], category_ids)
    return ScoredModel(score_predictions(truth, predictions, ng_classes=job.ng_classes), truth, predictions)


def publish(scored, job, chosen_iteration=None):
    """Log and save the scores of the final model.

    Args:
        scored: ScoredModel.
        job: TrainJob.
        chosen_iteration: Iteration of the model if it was chosen by its validation score.
    """
    report = {**scored.report, "chosen_iteration": chosen_iteration}
    if report["verdict"]:
        update_model_info(job.output_dir, suggested_threshold=report["verdict"]["suggested_threshold"])
    save_validation(job.output_dir, scored.ground_truth, scored.predictions, report)
    for line in format_scores(report):
        logger.info(line)
    if chosen_iteration:
        logger.info("This model was chosen on these validation images, so expect somewhat lower scores on new images.")


def _to_coco(instances, image_id, category_ids):
    boxes, scores, classes = instances.pred_boxes.tensor, instances.scores, instances.pred_classes
    return [
        {"image_id": image_id, "category_id": category_ids[cls], "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score}
        for (x1, y1, x2, y2), score, cls in zip(boxes.tolist(), scores.tolist(), classes.tolist())
    ]
