"""Custom Detectron2 trainer that reports to the GUI."""

import torch
from detectron2.engine import DefaultTrainer, HookBase

from .train_job import REPORT_PERIOD


class ReportHook(HookBase):
    """Sends the training metrics to the GUI, checks the model, and stops when asked to."""

    def __init__(self, reporter, checks):
        self._reporter = reporter
        self._checks = checks

    def after_step(self):
        self._reporter.stop_if_requested()
        iteration = self.trainer.iter + 1
        if iteration % REPORT_PERIOD == 0:
            latest = {name: value[0] for name, value in self.trainer.storage.latest().items()}
            self._reporter.metrics(iteration, latest.pop("total_loss", None), **latest)
        self._checks.after_iteration(iteration, self._save)

    def _save(self, path):
        torch.save({"model": self.trainer.model.state_dict()}, path)


class AlchemyTrainer(DefaultTrainer):
    """Detectron2 trainer that reports through a TrainReporter."""

    def __init__(self, cfg, reporter, checks):
        self._report_hook = ReportHook(reporter, checks)
        super().__init__(cfg)

    def build_hooks(self):
        return [*super().build_hooks(), self._report_hook]
