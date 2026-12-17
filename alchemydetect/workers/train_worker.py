"""Background process for training.

Training runs in a separate process to avoid GIL issues and CUDA context conflicts.
Communication with the GUI happens via multiprocessing.Queue (metrics/logs)
and multiprocessing.Event (stop signal).
"""

import json
import logging
import os
import shutil
import sys
import traceback
from dataclasses import replace

from alchemydetect.core.train_job import TrainReporter
from alchemydetect.workers.spawn_process import SpawnProcess


class ReporterLogHandler(logging.Handler):
    """Sends log records to the GUI."""

    def __init__(self, reporter):
        super().__init__()
        self._reporter = reporter
        self.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record):
        try:
            self._reporter.log(self.format(record))
        except Exception:
            pass


def _train_process_entry(job, metric_queue, stop_event):
    """Entry point for the training child process.

    Args:
        job: TrainJob.
        metric_queue: multiprocessing.Queue for sending metrics/logs to parent.
        stop_event: multiprocessing.Event for receiving stop signal from parent.
    """
    reporter = TrainReporter(metric_queue, stop_event)
    try:
        root_logger = logging.getLogger()
        root_logger.addHandler(ReporterLogHandler(reporter))
        root_logger.setLevel(logging.INFO)
        # Detectron2 sets up its own output unless its logger is already enabled. Its messages
        # reach the root handler above, so a second handler here would log each line twice.
        logging.getLogger("detectron2").setLevel(logging.INFO)

        run_training(job, reporter)
        reporter.log("Training completed successfully!")
        reporter.status("completed")
    except SystemExit:
        reporter.status("stopped")
    except Exception:
        reporter.log(f"Training error:\n{traceback.format_exc()}")
        reporter.status("error")


def run_training(job, reporter):
    """Prepare the data, train with the backend of the model, and validate."""
    # Import heavy deps only in the child process
    from alchemydetect.core.augmentation import add_changed_copies
    from alchemydetect.core.backends import get_backend
    from alchemydetect.core.dataset_utils import get_class_names
    from alchemydetect.core.device import describe_device, resolve_device
    from alchemydetect.core.model_catalog import get_entry
    from alchemydetect.core.model_checks import EarlyStop, ModelChecks
    from alchemydetect.core.model_info import write_model_info
    from alchemydetect.core.tiling import cut_dataset

    # Decided here, in the child process, so the GUI process never initializes a CUDA context.
    job = replace(job, device=resolve_device(job.device))
    device = describe_device(job.device)
    reporter.log(f"Device: {device}")
    reporter.device(device)

    os.makedirs(job.output_dir, exist_ok=True)
    if job.tiling:
        tiles_json = cut_dataset(
            job.train_json,
            job.train_images,
            os.path.join(job.output_dir, "tiles"),
            job.tiling,
            log_fn=reporter.log,
            should_stop=reporter.stop_requested,
        )
        if tiles_json is None:
            sys.exit(0)
        job = replace(job, train_json=tiles_json)

    shutil.rmtree(job.work_dir, ignore_errors=True)
    if job.augment:
        copies_json = add_changed_copies(
            job.train_json,
            job.train_images,
            job.work_dir / "copies",
            job.augment,
            log_fn=reporter.log,
            should_stop=reporter.stop_requested,
        )
        if copies_json is None:
            sys.exit(0)
        job = replace(job, train_json=copies_json)

    # Names must be ordered by category id to match the class indices (see get_class_names).
    class_names = get_class_names(job.train_json)
    with open(os.path.join(job.output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    reporter.log(f"Saved class mapping: {class_names}")
    backend = get_entry(job.model_name)["backend"]
    write_model_info(job.output_dir, backend, job.model_name, tiling=job.tiling, ng_classes=job.ng_classes)

    backend = get_backend(backend)
    checks = ModelChecks(job, reporter, backend)
    try:
        backend.train(job, reporter, checks)
    except EarlyStop:
        checks.stopped_early()
    finally:
        shutil.rmtree(job.work_dir, ignore_errors=True)
    checks.finish()


class TrainProcess(SpawnProcess):
    """Manages a child process that trains a model."""

    def start(self, job):
        """Start training a TrainJob in a child process."""
        self._spawn(_train_process_entry, (job,))
