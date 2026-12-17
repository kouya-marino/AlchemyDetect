"""RF-DETR models (Apache-2.0), an optional install: ``pip install alchemydetect[rfdetr]``."""

import json
import math
import shutil
import sys
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

from alchemydetect.core.model_catalog import get_entry
from alchemydetect.core.train_job import REPORT_PERIOD

WEIGHTS_FILENAME = "model_final.pth"

# Same floor as Detectron2, so that validation scores of both can be compared.
MIN_SCORE = 0.05

# Training below uses torchvision to resize, which smooths. Inference has to do the same.
ANTIALIAS = True


def missing_packages():
    if find_spec("rfdetr") and find_spec("pytorch_lightning"):
        return None
    return 'RF-DETR models need an extra package. Install it with:\n\npip install "alchemydetect[rfdetr]"'


def _support_older_torch():
    """RF-DETR 1.13 uses ``torch.serialization.safe_globals``, which PyTorch only has since 2.5."""
    import torch

    if hasattr(torch.serialization, "safe_globals"):
        return

    @contextmanager
    def safe_globals(allowed):
        before = list(torch.serialization.get_safe_globals())  # a copy, it returns the live list
        torch.serialization.add_safe_globals(allowed)
        try:
            yield
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(before)

    torch.serialization.safe_globals = safe_globals


def train(job, reporter):
    _support_older_torch()
    import rfdetr
    import rfdetr.training

    work_dir = Path(job.output_dir) / "rfdetr"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    num_images, class_names = _write_dataset(job, work_dir / "dataset")

    # RF-DETR counts in epochs, but the trainer can stop at an exact number of iterations.
    epochs = math.ceil(job.max_iter * job.batch_size / num_images) + 1
    reporter.log("Downloading pretrained weights if needed...")
    reporter.status("downloading")
    model = getattr(rfdetr, get_entry(job.model_name)["variant"])(
        num_classes=len(class_names),
        device=job.device,
        fused_optimizer=False,  # fails with the mask models on PyTorch 2.4 with a GPU
    )

    original = rfdetr.training.build_trainer
    callback = _make_callback(reporter)
    rfdetr.training.build_trainer = lambda *args, **kwargs: original(
        *args,
        **{**kwargs, "max_steps": job.max_iter, "extra_callbacks": [*kwargs.get("extra_callbacks", ()), callback]},
    )
    try:
        reporter.log("Weights loaded. Starting training...")
        model.train(
            dataset_dir=str(work_dir / "dataset"),
            output_dir=str(work_dir / "run"),
            device=job.device,
            resolution=job.image_size,
            epochs=epochs,
            batch_size=job.batch_size,
            grad_accum_steps=1,
            lr=job.lr,
            lr_encoder=job.lr * 1.5,  # the proportion of RF-DETR's defaults
            num_workers=2 if sys.platform == "linux" else 0,
            augmentation_backend="torchvision",
            checkpoint_interval=epochs,
            eval_interval=epochs,
            tensorboard=False,
            progress_bar=None,
        )
    finally:
        rfdetr.training.build_trainer = original

    # The averaged weights of the last iteration. RF-DETR's "best" file is chosen by a validation
    # score, which would make our own validation scores look better than they are.
    weights = Path(job.output_dir) / WEIGHTS_FILENAME
    shutil.copyfile(work_dir / "run" / "last_ema.pth", weights)
    shutil.rmtree(work_dir)
    return load_detector(str(weights), MIN_SCORE, job.device)


def load_detector(weights_path, threshold, device, config_path=None):
    missing = missing_packages()
    if missing:
        raise RuntimeError(missing)
    _support_older_torch()
    import rfdetr

    model = rfdetr.RFDETR.from_checkpoint(weights_path, device=device)
    class_names = json.loads((Path(weights_path).parent / "class_names.json").read_text(encoding="utf-8"))

    def detect(image_bgr):
        image_rgb = image_bgr[:, :, ::-1].copy()
        found = model.predict(image_rgb, threshold=threshold, include_source_image=False, antialias=ANTIALIAS)
        return _to_instances(found, image_bgr.shape[:2], len(class_names))

    return detect


def _to_instances(found, image_size, num_classes):
    """Convert supervision ``Detections`` to Detectron2 ``Instances``."""
    import numpy as np
    import torch
    from detectron2.structures import Boxes, Instances

    keep = found.class_id < num_classes  # the model has an extra "no object" class
    order = np.argsort(-found.confidence[keep], kind="stable")
    instances = Instances(image_size)
    instances.pred_boxes = Boxes(torch.from_numpy(found.xyxy[keep][order].astype(np.float32)).reshape(-1, 4))
    instances.pred_boxes.clip(image_size)
    instances.scores = torch.from_numpy(found.confidence[keep][order].astype(np.float32))
    instances.pred_classes = torch.from_numpy(found.class_id[keep][order].astype(np.int64))
    if found.mask is not None:
        masks = np.asarray(found.mask)[keep][order].astype(bool)
        instances.pred_masks = torch.from_numpy(masks).reshape(-1, *image_size)
    return instances


def _write_dataset(job, dataset_dir):
    """Write the folder layout RF-DETR expects, with links to the original images.

    Returns:
        (number of training images, class names).
    """
    coco = json.loads(Path(job.train_json).read_text(encoding="utf-8"))
    categories = sorted(coco["categories"], key=lambda cat: cat["id"])
    new_ids = {cat["id"]: i for i, cat in enumerate(categories, start=1)}
    # No supercategory: RF-DETR drops a class that has the name of another one's supercategory.
    coco["categories"] = [{"id": new_ids[cat["id"]], "name": cat["name"]} for cat in categories]
    coco["annotations"] = [{**ann, "category_id": new_ids[ann["category_id"]]} for ann in coco["annotations"]]
    coco["images"] = [
        {**img, "file_name": str(Path(job.train_images, img["file_name"]).resolve())} for img in coco["images"]
    ]
    _check_image_sizes(coco["images"])

    # RF-DETR insists on validation images. Its scores are not used, so one image is enough.
    with_objects = {ann["image_id"] for ann in coco["annotations"]}
    sample = next((img for img in coco["images"] if img["id"] in with_objects), coco["images"][0])
    valid = {
        **coco,
        "images": [sample],
        "annotations": [ann for ann in coco["annotations"] if ann["image_id"] == sample["id"]],
    }
    for split, data in (("train", coco), ("valid", valid)):
        path = dataset_dir / split / "_annotations.coco.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return len(coco["images"]), [cat["name"] for cat in categories]


def _check_image_sizes(images):
    """Raise ValueError if an image is not as labelled, for example because of an EXIF rotation."""
    from PIL import Image

    for img in images:
        with Image.open(img["file_name"]) as image:
            width, height = image.size
            if image.getexif().get(274, 1) >= 5:  # EXIF orientation, turned by 90 degrees when loaded
                width, height = height, width
        if (width, height) != (img["width"], img["height"]):
            raise ValueError(
                f"{img['file_name']} is {width} x {height} pixels when loaded, "
                f"but the annotation file says {img['width']} x {img['height']}"
            )


def _make_callback(reporter):
    from pytorch_lightning.callbacks import Callback

    class ReportCallback(Callback):
        """Sends the loss to the GUI and stops when asked to."""

        def on_train_start(self, trainer, pl_module):
            reporter.status("running")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            reporter.stop_if_requested()
            if trainer.global_step % REPORT_PERIOD == 0:
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs
                reporter.metrics(trainer.global_step, float(loss))

    return ReportCallback()
