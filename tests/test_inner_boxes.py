"""Tests for removing boxes inside stronger boxes of the same class."""

import numpy as np
import torch
from detectron2.structures import Boxes, Instances

from alchemydetect.core.inner_boxes import boxes_to_keep, remove_inner_boxes

LARGE, INNER, BESIDE = [0, 0, 100, 100], [10, 10, 30, 30], [90, 0, 190, 100]


def test_a_weaker_box_inside_is_removed():
    assert boxes_to_keep([INNER, LARGE, BESIDE], [0.6, 0.9, 0.7], [0, 0, 0]) == [1, 2]


def test_a_stronger_small_box_stays():
    assert boxes_to_keep([INNER, LARGE], [0.9, 0.6], [0, 0]) == [0, 1]


def test_other_classes_stay():
    assert boxes_to_keep([INNER, LARGE], [0.6, 0.9], [0, 1]) == [0, 1]


def test_half_of_the_box_has_to_be_inside():
    assert boxes_to_keep([LARGE, [49, 0, 149, 100]], [0.9, 0.8], [0, 0]) == [0]
    assert boxes_to_keep([LARGE, [51, 0, 151, 100]], [0.9, 0.8], [0, 0]) == [0, 1]


def test_a_removed_box_removes_nothing():
    # The middle box is removed by the first one. The last one only overlaps the middle box.
    boxes = [[0, 0, 100, 100], [40, 0, 140, 100], [101, 0, 139, 100]]
    assert boxes_to_keep(boxes, [0.9, 0.8, 0.7], [0, 0, 0]) == [0, 2]


def test_equal_boxes_leave_one():
    assert boxes_to_keep([LARGE, LARGE], [0.8, 0.8], [0, 0]) == [0]


def test_the_best_score_per_class_and_the_threshold_do_not_matter():
    rng = np.random.default_rng(0)
    start = rng.uniform(0, 80, (60, 2))
    boxes = np.concatenate([start, start + rng.uniform(5, 60, (60, 2))], axis=1)
    scores, classes = rng.uniform(0.05, 1, 60), rng.integers(0, 3, 60)
    keep = boxes_to_keep(boxes, scores, classes)
    assert 0 < len(keep) < 60
    for c in range(3):
        assert scores[keep][classes[keep] == c].max() == scores[classes == c].max()
    strong = np.flatnonzero(scores >= 0.5)  # a higher threshold gives the same boxes above it
    kept = [int(strong[i]) for i in boxes_to_keep(boxes[strong], scores[strong], classes[strong])]
    assert kept == [i for i in keep if scores[i] >= 0.5]


def _instances(boxes, scores):
    instances = Instances((200, 200))
    instances.pred_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
    instances.scores = torch.tensor(scores)
    instances.pred_classes = torch.zeros(len(scores), dtype=torch.int64)
    instances.pred_masks = torch.arange(len(scores))[:, None, None].expand(-1, 200, 200) > 0
    return instances


def test_masks_are_removed_with_their_boxes():
    found = remove_inner_boxes(_instances([INNER, LARGE], [0.6, 0.9]))
    assert found.pred_boxes.tensor.tolist() == [LARGE] and found.pred_masks.all() and len(found.pred_masks) == 1


def test_no_detections():
    assert len(remove_inner_boxes(_instances([], []))) == 0


def test_worker_and_saved_settings(tmp_path, monkeypatch):
    import cv2

    from alchemydetect.core.prediction_writer import build_predictions
    from alchemydetect.workers.inference_base import ImageInferenceWorker

    path = str(tmp_path / "a.png")
    cv2.imwrite(path, np.zeros((200, 200, 3), np.uint8))

    def run(remove_inner):
        worker, results = ImageInferenceWorker([path], remove_inner=remove_inner), []
        monkeypatch.setattr(worker, "_setup", lambda: (lambda image: _instances([INNER, LARGE], [0.6, 0.9]), None))
        worker.result_ready.connect(lambda *result: results.append(result))
        worker.run()  # in this thread
        return results

    assert len(run(False)[0][1]) == 2
    results = run(True)
    assert len(results[0][1]) == 1
    assert build_predictions(results, ["a"], inner_boxes_removed=True)["info"]["inner_boxes_removed"] is True
    assert "inner_boxes_removed" not in build_predictions(results, ["a"])["info"]
