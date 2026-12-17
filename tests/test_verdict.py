"""Tests for the NG / OK verdict."""

from alchemydetect.core.validation_scores import format_scores, score_predictions
from alchemydetect.core.verdict import count_errors, ng_detections, threshold_options


def test_ng_detections():
    classes, scores = ["hole", "knot", "hole", "stain"], [0.6, 0.9, 0.8, 0.4]
    assert ng_detections(classes, scores, {"hole", "stain"}, 0.5) == [2, 0]
    assert ng_detections(classes, scores, {"hole", "stain"}, 0.5, {"stain": 0.3, "hole": 0.7}) == [2, 3]
    assert ng_detections(classes, scores, {"crack"}, 0.1) == []


def test_count_errors():
    assert count_errors([0.9, 0.5, 0.0], [0.5, 0.1], 0.5) == (1, 1)


def test_threshold_options_put_missed_images_first():
    options = threshold_options([0.9, 0.8, 0.3], [0.5, 0.1, 0.0])
    assert [(o["missed_ng"], o["false_alarms"]) for o in options] == [(0, 1), (1, 0)]
    assert 0.1 < options[0]["threshold"] <= 0.3
    assert 0.5 < options[1]["threshold"] <= 0.8


def test_threshold_option_in_the_middle_of_a_gap():
    (option,) = threshold_options([0.9, 0.8], [0.2, 0.1])
    assert option["missed_ng"] == option["false_alarms"] == 0
    assert abs(option["threshold"] - 0.5) < 0.02


def test_no_suggestion_without_both_kinds_of_images():
    assert threshold_options([], [0.1]) == threshold_options([0.1], []) == []


def test_verdict_in_the_validation_scores():
    box = [10, 10, 20, 20]
    truth = {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 99, "height": 99} for i in (1, 2, 3, 4)],
        "categories": [{"id": 1, "name": "hole"}, {"id": 2, "name": "knot"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": box},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": box},
            {"id": 3, "image_id": 3, "category_id": 2, "bbox": box},
            {"id": 4, "image_id": 4, "category_id": 2, "bbox": [50, 50, 40, 40], "iscrowd": 1},
        ],
    }
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": box, "score": 0.9},
        {"image_id": 2, "category_id": 1, "bbox": [60, 60, 9, 9], "score": 0.3},  # wrong place still counts as NG
        {"image_id": 3, "category_id": 2, "bbox": box, "score": 0.95},  # an OK class never makes an image NG
        {"image_id": 3, "category_id": 1, "bbox": box, "score": 0.2},
        {"image_id": 4, "category_id": 1, "bbox": [55, 55, 9, 9], "score": 0.9},  # in an ignore region
    ]
    report = score_predictions(truth, predictions, ng_classes=["hole"])
    verdict = report["verdict"]
    assert (verdict["ng_images"], verdict["ok_images"]) == (2, 2)
    assert (verdict["missed_ng"], verdict["false_alarms"]) == (1, 0)
    assert verdict["options"][0]["missed_ng"] == 0 and verdict["options"][0]["false_alarms"] == 0
    assert 0.2 < verdict["suggested_threshold"] <= 0.3
    assert "Suggested threshold: 0.2" in "\n".join(format_scores(report))
    assert score_predictions(truth, predictions)["verdict"] is None
