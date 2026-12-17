"""Available models."""

from .backends import DETECTRON2, LIBREYOLO, NANODET, RFDETR, ULTRALYTICS

# Detectron2 models: user-friendly name -> model zoo config path and task type
_DETECTRON2_MODELS = {
    # Object Detection
    "Faster R-CNN (R50-FPN)": {
        "config": "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml",
        "task": "detection",
    },
    "Faster R-CNN (R101-FPN)": {
        "config": "COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml",
        "task": "detection",
    },
    "Faster R-CNN (X101-FPN)": {
        "config": "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml",
        "task": "detection",
    },
    # Detectron2 only has this one with masks; build_cfg switches them off for detection.
    "Cascade R-CNN (R50-FPN)": {
        "config": "Misc/cascade_mask_rcnn_R_50_FPN_3x.yaml",
        "task": "detection",
    },
    "RetinaNet (R50-FPN)": {
        "config": "COCO-Detection/retinanet_R_50_FPN_3x.yaml",
        "task": "detection",
    },
    "RetinaNet (R101-FPN)": {
        "config": "COCO-Detection/retinanet_R_101_FPN_3x.yaml",
        "task": "detection",
    },
    # Instance Segmentation
    "Mask R-CNN (R50-FPN)": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml",
        "task": "instance_segmentation",
    },
    "Mask R-CNN (R101-FPN)": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml",
        "task": "instance_segmentation",
    },
    "Mask R-CNN (X101-FPN)": {
        "config": "COCO-InstanceSegmentation/mask_rcnn_X_101_32x8d_FPN_3x.yaml",
        "task": "instance_segmentation",
    },
    "Cascade Mask R-CNN (R50-FPN)": {
        "config": "Misc/cascade_mask_rcnn_R_50_FPN_3x.yaml",
        "task": "instance_segmentation",
    },
}


# RF-DETR models: size -> class in the rfdetr package and its image size. Only models under the
# Apache-2.0 license; the XL and 2XL detection models have another one.
_RFDETR_MODELS = {
    "Nano": ("RFDETRNano", 384),
    "Small": ("RFDETRSmall", 512),
    "Medium": ("RFDETRMedium", 576),
    "Large": ("RFDETRLarge", 704),
}
_RFDETR_MASK_MODELS = {
    "Nano": ("RFDETRSegNano", 312),
    "Small": ("RFDETRSegSmall", 384),
    "Medium": ("RFDETRSegMedium", 432),
    "Large": ("RFDETRSegLarge", 504),
    "XLarge": ("RFDETRSegXLarge", 624),
    "2XLarge": ("RFDETRSeg2XLarge", 768),
}


def _rfdetr_entry(variant, image_size, task):
    # The image size has to be a multiple of the patch size times the number of windows.
    step = 32 if task == "detection" else 12 if variant == "RFDETRSegNano" else 24
    return {
        "backend": RFDETR,
        "variant": variant,
        "task": task,
        "image_size": image_size,
        "image_size_step": step,
        "lr": 0.0001,
        "batch_size": 4 if image_size <= 600 else 2,
    }


# YOLO26 models: size -> letter in the Ultralytics model names
_YOLO26_SIZES = {"Nano": "n", "Small": "s", "Medium": "m", "Large": "l", "XLarge": "x"}


def _yolo26_entry(variant, task):
    return {
        "backend": ULTRALYTICS,
        "variant": variant,
        "task": task,
        "image_size": 640,
        "image_size_step": 32,
        "lr": 0.001,
        "batch_size": 8,
        "license": "AGPL-3.0",
    }


# YOLOv9 and YOLOX models: name -> weights file of LibreYOLO and image size
_LIBREYOLO_MODELS = {
    "YOLOv9 (Tiny)": ("LibreYOLO9t", 640),
    "YOLOv9 (Small)": ("LibreYOLO9s", 640),
    "YOLOv9 (Medium)": ("LibreYOLO9m", 640),
    "YOLOv9 (Compact)": ("LibreYOLO9c", 640),
    "YOLOX (Nano)": ("LibreYOLOXn", 416),
    "YOLOX (Tiny)": ("LibreYOLOXt", 416),
    "YOLOX (Small)": ("LibreYOLOXs", 640),
    "YOLOX (Medium)": ("LibreYOLOXm", 640),
    "YOLOX (Large)": ("LibreYOLOXl", 640),
    "YOLOX (XLarge)": ("LibreYOLOXx", 640),
}


# NanoDet-Plus models: name -> backbone width, name of the pretrained weights, image size
_NANODET_MODELS = {
    "NanoDet-Plus (m, 320)": ("1.0x", "m_320", 320),
    "NanoDet-Plus (m, 416)": ("1.0x", "m_416", 416),
    "NanoDet-Plus (m-1.5x, 320)": ("1.5x", "m-1.5x_320", 320),
    "NanoDet-Plus (m-1.5x, 416)": ("1.5x", "m-1.5x_416", 416),
}


# Maps user-friendly name -> backend, task, default settings and what the backend needs to know
MODEL_ZOO = {
    **{
        name: {"backend": DETECTRON2, "image_size": 800, "image_size_step": 1, "lr": 0.0025, "batch_size": 2, **entry}
        for name, entry in _DETECTRON2_MODELS.items()
    },
    **{f"RF-DETR ({size})": _rfdetr_entry(*model, "detection") for size, model in _RFDETR_MODELS.items()},
    **{
        f"RF-DETR Seg ({size})": _rfdetr_entry(*model, "instance_segmentation")
        for size, model in _RFDETR_MASK_MODELS.items()
    },
    **{f"YOLO26 ({size})": _yolo26_entry(f"yolo26{letter}", "detection") for size, letter in _YOLO26_SIZES.items()},
    **{
        f"YOLO26 Seg ({size})": _yolo26_entry(f"yolo26{letter}-seg", "instance_segmentation")
        for size, letter in _YOLO26_SIZES.items()
    },
    **{
        name: {
            "backend": LIBREYOLO,
            "variant": variant,
            "task": "detection",
            "image_size": image_size,
            "image_size_step": 32,
            "lr": 0.001,
            "batch_size": 8,
        }
        for name, (variant, image_size) in _LIBREYOLO_MODELS.items()
    },
    **{
        name: {
            "backend": NANODET,
            "variant": (width, weights_name),
            "task": "detection",
            "image_size": image_size,
            "image_size_step": 32,
            "lr": 0.001,
            "batch_size": 16,
        }
        for name, (width, weights_name, image_size) in _NANODET_MODELS.items()
    },
}


def get_model_names():
    """Return list of all available model names."""
    return list(MODEL_ZOO.keys())


def get_detection_models():
    """Return names of detection-only models."""
    return [k for k, v in MODEL_ZOO.items() if v["task"] == "detection"]


def get_segmentation_models():
    """Return names of instance segmentation models."""
    return [k for k, v in MODEL_ZOO.items() if v["task"] == "instance_segmentation"]


def get_entry(model_name):
    """Return the settings of a model: ``backend``, ``task``, ``image_size``, ``image_size_step``, ``lr``,
    ``batch_size``, and ``license`` if it is not a permissive one."""
    return MODEL_ZOO[model_name]


def get_config_path(model_name):
    """Return the Detectron2 model zoo config path for a given model name."""
    return MODEL_ZOO[model_name]["config"]


def get_task(model_name):
    """Return the task type ('detection' or 'instance_segmentation')."""
    return MODEL_ZOO[model_name]["task"]
