"""Training frameworks behind the models in the catalog.

Each backend is a module with these functions:

- ``missing_packages()``: None if it can be used, otherwise a message for the user. Cheap: it
  must not import the framework.
- ``train(job, reporter, checks)``: train in the current process and save the model as
  ``model_final.pth`` in ``job.output_dir``. After each iteration, call ``checks.after_iteration`` with
  a function that saves the current model in the same format. Temporary files go to ``job.work_dir``.
- ``load_detector(weights_path, threshold, device, config_path=None)``: load a saved model and
  return ``detect``. Only Detectron2 models have a config file.
- ``export_graph(weights_path)``: all but Detectron2, which has its own export. Return
  ``(module, spec, masks)``: a module from a prepared image to the outputs that
  ``alchemydetect.core.candidates`` describes, its CandidateSpec, and False, "whole" or "parts".

``detect`` is a function from a BGR image to Detectron2 ``Instances`` on the CPU, in the
coordinates of that image. Tiles, validation, the verdict and saving work on ``Instances``, so
they are the same for every backend.
"""

from importlib import import_module

DETECTRON2 = "detectron2"
RFDETR = "rfdetr"
ULTRALYTICS = "ultralytics"
LIBREYOLO = "libreyolo"
NANODET = "nanodet"

_MODULES = {
    DETECTRON2: "detectron2_backend",
    RFDETR: "rfdetr_backend",
    ULTRALYTICS: "ultralytics_backend",
    LIBREYOLO: "libreyolo_backend",
    NANODET: "nanodet_backend",
}


def get_backend(name):
    """Return the backend module.

    Raises:
        ValueError: For a model from a newer version with an unknown backend.
    """
    if name not in _MODULES:
        raise ValueError(f'This version can\'t use models of type "{name}"')
    return import_module(f"{__name__}.{_MODULES[name]}")
