"""Detectron2 models: Faster, Cascade and Mask R-CNN, and RetinaNet."""

import os
from pathlib import Path

TRAIN_DATASET = "alchemy_train"


def missing_packages():
    return None  # Detectron2 is required by the app itself


def train(job, reporter):
    from alchemydetect.core.config_builder import build_cfg
    from alchemydetect.core.dataset_utils import register_coco_dataset
    from alchemydetect.core.inferencer import make_detector
    from alchemydetect.core.trainer import AlchemyTrainer

    register_coco_dataset(TRAIN_DATASET, job.train_json, job.train_images)
    cfg = build_cfg(job, TRAIN_DATASET)
    with open(os.path.join(job.output_dir, "config.yaml"), "w") as f:
        f.write(cfg.dump())

    reporter.log(f"Downloading pretrained weights if needed...\n  {cfg.MODEL.WEIGHTS}")
    reporter.status("downloading")
    trainer = AlchemyTrainer(cfg, reporter)
    trainer.resume_or_load(resume=False)
    reporter.log("Weights loaded. Starting training...")
    reporter.status("running")
    trainer.train()
    trainer.model.eval()
    return make_detector(trainer.model, cfg)


def load_detector(weights_path, threshold, device, config_path=None):
    from alchemydetect.core.inferencer import load_predictor

    config_path = config_path or str(Path(weights_path).parent / "config.yaml")
    predictor, _ = load_predictor(config_path, weights_path, threshold, device)
    return lambda image_bgr: predictor(image_bgr)["instances"].to("cpu")
