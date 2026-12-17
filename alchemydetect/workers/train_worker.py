"""Background process for Detectron2 training.

Training runs in a separate process to avoid GIL issues and CUDA context conflicts.
Communication with the GUI happens via multiprocessing.Queue (metrics/logs)
and multiprocessing.Event (stop signal).
"""

import logging
import os
import sys
import traceback

from alchemydetect.core.device import AUTO
from alchemydetect.workers.spawn_process import SpawnProcess


def _train_process_entry(
    cfg_yaml, output_dir, dataset_info, tiling, device_choice, ng_classes, metric_queue, stop_event
):
    """Entry point for the training child process.

    Args:
        cfg_yaml: Serialized Detectron2 config (YAML string).
        output_dir: Output directory path.
        dataset_info: Dict with dataset registration info (names, paths, json paths).
        tiling: TileSettings to train on tiles, or None.
        device_choice: "auto", "cuda" or "cpu".
        ng_classes: Names of the classes that make an image NG, or None.
        metric_queue: multiprocessing.Queue for sending metrics/logs to parent.
        stop_event: multiprocessing.Event for receiving stop signal from parent.
    """
    try:
        # Import heavy deps only in the child process
        from detectron2.config import get_cfg

        from alchemydetect.core.dataset_utils import get_class_names, register_coco_dataset
        from alchemydetect.core.device import describe_device, resolve_device
        from alchemydetect.core.model_info import write_model_info
        from alchemydetect.core.tiling import cut_dataset
        from alchemydetect.core.trainer import AlchemyTrainer, QueueLogHandler

        # Set up logging to redirect to the queue
        queue_handler = QueueLogHandler(metric_queue)
        queue_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S"))

        root_logger = logging.getLogger()
        root_logger.addHandler(queue_handler)
        root_logger.setLevel(logging.INFO)

        # Detectron2 sets up its own output unless its logger is already enabled. Its messages
        # reach the root handler above, so a second handler here would log each line twice.
        logging.getLogger("detectron2").setLevel(logging.INFO)

        device = resolve_device(device_choice)
        os.makedirs(output_dir, exist_ok=True)
        if tiling:
            train = dataset_info[0]
            tiles_json = cut_dataset(
                train["json_path"],
                train["image_root"],
                os.path.join(output_dir, "tiles"),
                tiling,
                log_fn=lambda msg: metric_queue.put({"type": "log", "msg": msg}),
                should_stop=stop_event.is_set,
            )
            if tiles_json is None:
                sys.exit(0)
            dataset_info = [{**train, "json_path": tiles_json}, *dataset_info[1:]]

        # Re-register datasets in the child process (spawn creates a fresh process)
        for ds in dataset_info:
            register_coco_dataset(ds["name"], ds["json_path"], ds["image_root"])
            metric_queue.put({"type": "log", "msg": f"Registered dataset: {ds['name']}"})

        # Reconstruct config from YAML string via temp file
        tmp_cfg_path = os.path.join(output_dir, "_tmp_config.yaml")
        with open(tmp_cfg_path, "w") as f:
            f.write(cfg_yaml)

        cfg = get_cfg()
        cfg.merge_from_file(tmp_cfg_path)
        cfg.OUTPUT_DIR = output_dir

        # Decide the compute device here, in the child process, so the GUI
        # process never initializes a CUDA context (see config_builder).
        cfg.MODEL.DEVICE = device
        cfg.freeze()

        os.remove(tmp_cfg_path)

        # Save config for later inference use
        with open(os.path.join(output_dir, "config.yaml"), "w") as f:
            f.write(cfg.dump())

        write_model_info(output_dir, tiling, ng_classes)

        # Save class mapping for inference. Names must be ordered by category id
        # to match Detectron2's contiguous class id mapping (see get_class_names).
        import json

        train_info = dataset_info[0]
        class_names = get_class_names(train_info["json_path"])
        with open(os.path.join(output_dir, "class_names.json"), "w") as f:
            json.dump(class_names, f)
        metric_queue.put({"type": "log", "msg": f"Saved class mapping: {class_names}"})

        device_str = describe_device(device)
        metric_queue.put({"type": "log", "msg": f"Device: {device_str}"})
        metric_queue.put({"type": "device", "device": device_str})

        # Check if pretrained weights need downloading
        weights_path = cfg.MODEL.WEIGHTS
        if weights_path.startswith("http://") or weights_path.startswith("https://"):
            metric_queue.put(
                {
                    "type": "log",
                    "msg": f"Downloading pretrained weights...\n  {weights_path}",
                }
            )
            metric_queue.put({"type": "status", "status": "downloading"})

        metric_queue.put({"type": "log", "msg": "Initializing trainer..."})
        metric_queue.put({"type": "status", "status": "running"})

        trainer = AlchemyTrainer(cfg, metric_queue, stop_event)
        trainer.resume_or_load(resume=False)
        metric_queue.put({"type": "log", "msg": "Weights loaded. Starting training..."})
        trainer.train()

        metric_queue.put({"type": "log", "msg": "Training completed successfully!"})
        metric_queue.put({"type": "status", "status": "completed"})

    except SystemExit:
        metric_queue.put({"type": "status", "status": "stopped"})
    except Exception:
        tb = traceback.format_exc()
        metric_queue.put({"type": "log", "msg": f"Training error:\n{tb}"})
        metric_queue.put({"type": "status", "status": "error"})


class TrainProcess(SpawnProcess):
    """Manages a child process that runs Detectron2 training."""

    def start(self, cfg, dataset_info, tiling=None, device=AUTO, ng_classes=None):
        """Start training in a child process.

        Args:
            cfg: A Detectron2 CfgNode (will be serialized to YAML).
            dataset_info: List of dicts with keys 'name', 'json_path', 'image_root'.
                The first one is the training set.
            tiling: Optional TileSettings to cut the training images into tiles.
            device: "auto", "cuda" or "cpu".
            ng_classes: Optional names of the classes that make an image NG.
        """
        self._spawn(_train_process_entry, (cfg.dump(), cfg.OUTPUT_DIR, dataset_info, tiling, device, ng_classes))
