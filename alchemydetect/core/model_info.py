"""Settings saved next to a trained model that inference needs, in ``model_info.json``."""

import json
from pathlib import Path

from .backends import DETECTRON2
from .tiling import TileSettings

MODEL_INFO_FILENAME = "model_info.json"


def read_model_info(model_dir):
    """Return the saved settings, or an empty dict for models from before they were saved."""
    path = Path(model_dir) / MODEL_INFO_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_model_info(model_dir, backend=DETECTRON2, model_name=None, tiling=None, ng_classes=None):
    """Save the settings of a new model.

    Args:
        model_dir: Folder of the model.
        backend: Framework of the model, see ``alchemydetect.core.backends``.
        model_name: Name in the model catalog.
        tiling: TileSettings, or None if it was trained on whole images.
        ng_classes: Names of the classes that make an image NG, or None for no verdict.
    """
    info = {
        "backend": backend,
        "model_name": model_name,
        "tiling": tiling.as_dict() if tiling else None,
        "ng_classes": ng_classes,
        "suggested_threshold": None,
    }
    _write(model_dir, info)


def update_model_info(model_dir, **values):
    """Change some of the saved settings."""
    _write(model_dir, {**read_model_info(model_dir), **values})


def read_backend(model_dir):
    """Return the framework of a model. Models from before it was saved are Detectron2 models."""
    return read_model_info(model_dir).get("backend", DETECTRON2)


def read_tiling(model_dir):
    """Return the TileSettings a model was trained with, or None for a model without tiles."""
    tiling = read_model_info(model_dir).get("tiling")
    return TileSettings(**tiling) if tiling else None


def _write(model_dir, info):
    (Path(model_dir) / MODEL_INFO_FILENAME).write_text(json.dumps(info, indent=2), encoding="utf-8")
