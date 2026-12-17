"""Tests for the validation scores."""

import json
import os

import pytest

from alchemydetect.core.validation_scores import format_scores, save_validation, score_predictions


def _truth(boxes_per_image, num_classes=2):
    """COCO dict; boxes_per_image has a list of (class id, bbox, extra fields) per image."""
    truth = {
        "images": [
            {"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(1, 1 + len(boxes_per_image))
        ],
        "annotations": [],
        "categories": [{"id": c, "name": f"class_{c}"} for c in range(1, num_classes + 1)],
    }
    for i, boxes in enumerate(boxes_per_image, start=1):
        for cls, bbox, *extra in boxes:
            truth["annotations"].append(
                {"id": len(truth["annotations"]) + 1, "image_id": i, "category_id": cls, "bbox": bbox, **dict(*extra)}
            )
    return truth


def _pred(image_id, cls, bbox, score=0.9):
    return {"image_id": image_id, "category_id": cls, "bbox": bbox, "score": score}


A, B, FAR = [10, 10, 20, 20], [50, 50, 20, 20], [80, 80, 10, 10]


def _counts(row):
    return row["found"], row["missed"], row["false"]


def test_found_missed_and_false():
    truth = _truth([[(1, A), (1, B)], [(2, A)], []])
    report = score_predictions(
        truth,
        [
            _pred(1, 1, [11, 11, 20, 20]),  # found
            _pred(1, 1, A, 0.8),  # a second box on the same object
            _pred(1, 1, B, 0.4),  # below the threshold, so missed
            _pred(2, 1, A),  # wrong class: false for class 1, class 2 is missed
        ],
    )
    first, second = report["classes"]
    assert _counts(first) == (1, 1, 2)
    assert first["precision"] == pytest.approx(1 / 3) and first["recall"] == 0.5
    assert _counts(second) == (0, 1, 0)
    assert second["precision"] is None and second["recall"] == 0
    assert _counts(report["total"]) == (1, 2, 2)
    assert report["images"] == {"with_objects": 2, "missed": 0, "without_objects": 1, "false_alarms": 0}


def test_image_counts():
    truth = _truth([[(1, A)], [(1, A)], [], []])
    report = score_predictions(truth, [_pred(1, 1, A), _pred(3, 1, A)])
    assert report["images"] == {"with_objects": 2, "missed": 1, "without_objects": 2, "false_alarms": 1}


def test_best_score_is_matched_first():
    report = score_predictions(_truth([[(1, A)]]), [_pred(1, 1, [12, 10, 20, 20], 0.6), _pred(1, 1, A, 0.9)])
    assert _counts(report["total"]) == (1, 0, 1)


def test_ignore_regions_are_neither_missed_nor_false():
    region = {"iscrowd": 1, "alchemyannotate_ignore": True}
    report = score_predictions(_truth([[(1, [40, 40, 40, 40], region)]]), [_pred(1, 2, B)])
    assert _counts(report["total"]) == (0, 0, 0)
    assert report["images"] == {"with_objects": 0, "missed": 0, "without_objects": 1, "false_alarms": 0}


def test_average_precision():
    truth = _truth([[(1, A), (1, B)], [(1, A)]])
    perfect = score_predictions(truth, [_pred(1, 1, A, 0.3), _pred(1, 1, B, 0.2), _pred(2, 1, A, 0.1)])
    assert perfect["total"]["ap"] == pytest.approx(1) and perfect["total"]["ap50"] == pytest.approx(1)
    assert perfect["classes"][1]["ap"] is None  # no labelled objects of class 2
    half = score_predictions(truth, [_pred(1, 1, A), _pred(2, 1, FAR)])
    assert 0 < half["total"]["ap50"] < 0.5


def test_no_predictions_and_no_labels():
    report = score_predictions(_truth([[(1, A)]]), [])
    assert report["total"]["recall"] == 0 and report["total"]["ap"] == 0
    assert score_predictions(_truth([[]]), [])["total"]["ap"] is None


def test_format_and_save(temp_dir):
    truth, predictions = _truth([[(1, A)], []]), [_pred(1, 1, A)]
    report = score_predictions(truth, predictions)
    text = "\n".join(format_scores(report))
    assert "class_1" in text and "100.0%" in text and "0 of 1" in text
    save_validation(temp_dir, truth, predictions, report)
    with open(os.path.join(temp_dir, "validation_scores.json")) as f:
        assert json.load(f) == report
    with open(os.path.join(temp_dir, "validation_predictions.json")) as f:
        saved = json.load(f)
    assert saved["images"] == truth["images"]
    assert score_predictions(truth, saved["annotations"]) == report


def test_detectron2_evaluator_maps_classes_to_category_ids(temp_dir):
    import torch
    from detectron2.structures import Boxes, Instances

    from alchemydetect.core.dataset_utils import register_coco_dataset
    from alchemydetect.core.trainer import ValidationEvaluator

    truth = _truth([[(7, A)]])
    truth["categories"] = [{"id": 7, "name": "dog"}, {"id": 3, "name": "cat"}]
    path = os.path.join(temp_dir, "val.json")
    with open(path, "w") as f:
        json.dump(truth, f)
    register_coco_dataset("test_val", path, temp_dir)

    evaluator = ValidationEvaluator("test_val", temp_dir)
    instances = Instances((100, 100))
    instances.pred_boxes = Boxes(torch.tensor([[10.0, 10.0, 30.0, 30.0]]))
    instances.scores = torch.tensor([0.9])
    instances.pred_classes = torch.tensor([1])  # second class by ascending id: 7
    evaluator.process([{"image_id": 1}], [{"instances": instances}])
    assert evaluator.evaluate()["bbox"]["AP50"] == pytest.approx(100)
