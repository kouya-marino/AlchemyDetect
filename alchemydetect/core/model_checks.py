"""Check the model on the validation images during training: keep the best one, and stop early.

Every check saves the model, loads it separately and scores it like at the end of training. So
the training itself is not disturbed, and it works the same for every backend.
"""

import gc
from pathlib import Path

from .validation import publish, score_model

FINAL_FILENAME = "model_final.pth"
LAST_FILENAME = "model_last.pth"
_CHECK_FILENAME = "model_check.pth"
_BEST_FILENAME = "model_best.pth"


class EarlyStop(Exception):
    """Raised inside the training loop to end it because the model stopped improving."""


class ModelChecks:
    """Backends call ``after_iteration`` in their training loop, and ``finish`` runs at the end."""

    def __init__(self, job, reporter, backend):
        self._job = job
        self._reporter = reporter
        self._backend = backend
        self._folder = Path(job.output_dir)
        self._best = None  # (score, iteration, scored model)
        self._without_improvement = 0
        self._last_iteration = 0
        self.count = 0
        for name in (_CHECK_FILENAME, _BEST_FILENAME, LAST_FILENAME):  # of an earlier training
            (self._folder / name).unlink(missing_ok=True)

    def after_iteration(self, iteration, save):
        """Check the model if it is time for it.

        Args:
            iteration: Number of finished iterations.
            save: Function that saves the current model to a path, in the format of the final model.

        Raises:
            EarlyStop: If the model has not improved for the wanted number of checks.
        """
        job = self._job
        if not (job.val_json and job.check_period) or iteration % job.check_period or iteration >= job.max_iter:
            return
        path = self._folder / _CHECK_FILENAME
        save(str(path))
        self.count += 1
        self._last_iteration = iteration
        scored = self._score(path)
        score = _score_of(scored)
        improved = self._best is None or score > self._best[0]
        self._reporter.log(
            f"Check at iteration {iteration}: AP50 {score[0] * 100:.1f}%, AP {score[1] * 100:.1f}%"
            f"{' (best so far)' if improved else ''}"
        )
        if improved:
            self._best = (score, iteration, scored)
            self._without_improvement = 0
            if job.keep_best:
                path.replace(self._folder / _BEST_FILENAME)
                return
        else:
            self._without_improvement += 1
        if job.patience and self._without_improvement >= job.patience:
            raise EarlyStop

    def stopped_early(self):
        """Use the model of the last check as the final one, after EarlyStop."""
        self._reporter.log(
            f"Stopped at iteration {self._last_iteration}: no improvement in {self._without_improvement} checks"
        )
        (self._folder / _CHECK_FILENAME).replace(self._folder / FINAL_FILENAME)

    def finish(self):
        """Choose the final model, then log and save its validation scores."""
        final, best = self._folder / FINAL_FILENAME, self._folder / _BEST_FILENAME
        if self._job.val_json:
            scored = self._score(final)
            chosen = None
            if self._job.keep_best and self._best and self._best[0] > _score_of(scored):
                _, chosen, scored = self._best
                final.replace(self._folder / LAST_FILENAME)
                best.replace(final)
                self._reporter.log(
                    f"Keeping the model of iteration {chosen}, the best one on the validation images. "
                    f"The last one is saved as {LAST_FILENAME}"
                )
            publish(scored, self._job, chosen_iteration=chosen)
        for name in (_CHECK_FILENAME, _BEST_FILENAME):
            (self._folder / name).unlink(missing_ok=True)

    def _score(self, path):
        import torch

        from .validation_scores import MIN_SCORE

        detect = self._backend.load_detector(str(path), MIN_SCORE, self._job.device)
        scored = score_model(detect, self._job, self._reporter.stop_if_requested)
        del detect
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # leave the memory to the training
        return scored


def _score_of(scored):
    """AP50 first, because the place of a detection matters more here than its exact border."""
    total = scored.report["total"]
    return total["ap50"] or 0.0, total["ap"] or 0.0
