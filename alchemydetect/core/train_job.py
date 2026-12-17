"""Description of one training run, and the channel a run reports through."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .augmentation import AugmentSettings
from .device import AUTO
from .tiling import TileSettings

REPORT_PERIOD = 20  # iterations between two loss values


@dataclass
class TrainJob:
    """Everything the training process needs to know. Paths are strings; ``val_*`` are optional."""

    model_name: str
    output_dir: str
    train_json: str
    train_images: str
    val_json: Optional[str] = None
    val_images: Optional[str] = None
    lr: float = 0.0025
    max_iter: int = 1000
    batch_size: int = 2
    image_size: int = 800
    tiling: Optional[TileSettings] = None
    augment: Optional[AugmentSettings] = None
    device: str = AUTO
    ng_classes: Optional[list] = None
    check_period: int = 0  # iterations between checks on the validation images, 0 for none
    keep_best: bool = False  # keep the model with the best check instead of the last one
    patience: int = 0  # checks without improvement before the training stops, 0 to never stop early

    @property
    def work_dir(self):
        """Folder for files that are only needed during training. It is deleted afterwards."""
        return Path(self.output_dir).resolve() / "work"


class TrainReporter:
    """Sends messages from the training process to the GUI, and carries the stop request."""

    def __init__(self, queue, stop_event):
        self._queue = queue
        self._stop_event = stop_event

    def stop_requested(self):
        return self._stop_event.is_set()

    def stop_if_requested(self):
        """End the training process if the user asked for it."""
        if self.stop_requested():
            self.log("Training stopped by user.")
            raise SystemExit(0)

    def log(self, msg):
        self._queue.put({"type": "log", "msg": msg})

    def status(self, status):
        self._queue.put({"type": "status", "status": status})

    def device(self, description):
        self._queue.put({"type": "device", "device": description})

    def metrics(self, iteration, total_loss, **values):
        self._queue.put({**values, "type": "metrics", "iter": iteration, "total_loss": total_loss})
