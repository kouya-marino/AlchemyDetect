"""Tests for keeping the best model and stopping early, with a fake backend."""

import json
from pathlib import Path

import pytest

from alchemydetect.core import model_checks
from alchemydetect.core.model_checks import EarlyStop, ModelChecks
from alchemydetect.core.train_job import TrainJob
from alchemydetect.core.validation import ScoredModel


class _Reporter:
    def __init__(self):
        self.lines = []

    def log(self, msg):
        self.lines.append(msg)

    def stop_if_requested(self):
        pass


class _Backend:
    """A model is a text file with its AP50."""

    @staticmethod
    def load_detector(weights_path, threshold, device):
        return float(Path(weights_path).read_text())


def _run(tmp_path, monkeypatch, scores, final=None, **options):
    """Train with one check per score, then finish. Returns (text of the final model, log, published)."""

    def score_model(ap50, job, stop):
        return ScoredModel({"total": {"ap50": ap50, "ap": ap50 / 2}}, {}, [])

    published = []
    monkeypatch.setattr(model_checks, "score_model", score_model)
    monkeypatch.setattr(
        model_checks, "publish", lambda scored, job, chosen_iteration: published.append((scored, chosen_iteration))
    )
    job = TrainJob("", str(tmp_path), "", "", val_json="val.json", max_iter=1000, check_period=10, **options)
    reporter = _Reporter()
    checks = ModelChecks(job, reporter, _Backend)
    try:
        for iteration in range(1, len(scores) * 10 + 10):
            value = scores[min(iteration // 10, len(scores)) - 1] if iteration >= 10 else 0
            checks.after_iteration(iteration, lambda path: Path(path).write_text(str(value)))
        (tmp_path / "model_final.pth").write_text(str(scores[-1] if final is None else final))
    except EarlyStop:
        checks.stopped_early()
    checks.finish()
    return (tmp_path / "model_final.pth").read_text(), reporter.lines, published


def test_keeps_the_best_model(tmp_path, monkeypatch):
    final, lines, published = _run(tmp_path, monkeypatch, [0.2, 0.6, 0.4], final=0.5, keep_best=True)
    assert final == "0.6" and published[0][1] == 20
    assert published[0][0].report["total"]["ap50"] == 0.6
    assert (tmp_path / "model_last.pth").read_text() == "0.5"
    assert sum("best so far" in line for line in lines) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_final.pth", "model_last.pth"]


def test_the_last_model_can_be_the_best(tmp_path, monkeypatch):
    final, _, published = _run(tmp_path, monkeypatch, [0.2, 0.6], final=0.7, keep_best=True)
    assert final == "0.7" and published[0][1] is None
    assert [p.name for p in tmp_path.iterdir()] == ["model_final.pth"]


@pytest.mark.parametrize("keep_best, expected", [(True, "0.6"), (False, "0.5")])
def test_stops_early(tmp_path, monkeypatch, keep_best, expected):
    final, lines, _ = _run(tmp_path, monkeypatch, [0.6, 0.4, 0.5, 0.9], patience=2, keep_best=keep_best)
    assert final == expected  # the check with 0.9 is never reached
    assert any("Stopped at iteration 30" in line for line in lines)


def test_improvement_starts_the_count_again(tmp_path, monkeypatch):
    final, lines, _ = _run(tmp_path, monkeypatch, [0.3, 0.2, 0.4, 0.3, 0.5], patience=2)
    assert final == "0.5" and not any("Stopped" in line for line in lines)


def test_no_checks_without_validation_images(tmp_path):
    job = TrainJob("", str(tmp_path), "", "", check_period=1, keep_best=True)
    checks = ModelChecks(job, _Reporter(), _Backend)
    checks.after_iteration(1, lambda path: pytest.fail("saved"))
    (tmp_path / "model_final.pth").write_text("x")
    checks.finish()
    assert checks.count == 0


def test_files_of_an_earlier_training_are_removed(tmp_path):
    (tmp_path / "model_last.pth").write_text("old")
    ModelChecks(TrainJob("", str(tmp_path), "", ""), _Reporter(), _Backend)
    assert not (tmp_path / "model_last.pth").exists()


def test_detectron2_hook_passes_a_loadable_model(tmp_path):
    import torch

    from alchemydetect.core.trainer import ReportHook

    saved = []
    checks = type(
        "Checks", (), {"after_iteration": lambda self, i, save: saved.append(save(str(tmp_path / "m.pth")))}
    )()
    reporter = type("R", (), {"stop_if_requested": lambda self: None})()
    hook = ReportHook(reporter, checks)
    hook.trainer = type("T", (), {"iter": 0, "model": torch.nn.Linear(2, 1)})()
    hook.after_step()
    assert set(torch.load(tmp_path / "m.pth", weights_only=True)["model"]) == {"weight", "bias"}


def test_report_is_json(tmp_path):
    from alchemydetect.core.validation import publish
    from alchemydetect.core.validation_scores import score_predictions

    truth = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "cat"}]}
    publish(ScoredModel(score_predictions(truth, []), truth, []), TrainJob("", str(tmp_path), "", ""))
    assert json.loads((tmp_path / "validation_scores.json").read_text())["chosen_iteration"] is None
