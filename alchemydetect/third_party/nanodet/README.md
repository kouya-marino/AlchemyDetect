# NanoDet

The files in this folder are copied from [NanoDet](https://github.com/RangiLyu/nanodet), commit
`be9b4a9001d7f9b6fc89c2df31ae8d428e35b4f0`, Copyright 2020-2021 RangiLyu. They are licensed under the
Apache License 2.0 (see `LICENSE`), not under the MIT license of AlchemyDetect.

NanoDet's files name these origins:

- Parts of `layers.py`, `losses.py`, `assigner.py` and `head.py`: MMDetection, Copyright 2018-2019 Open-MMLab
- The GhostNet blocks in `neck.py`: modified from
  [mobilenetv3.pytorch](https://github.com/d-li14/mobilenetv3.pytorch) and
  [pytorch-image-models](https://github.com/rwightman/pytorch-image-models)

NanoDet has no PyPI package, and installing it from GitHub leaves out some of its folders.

Only what NanoDet-Plus models need is included. Each file names the original files.

## Changes

- Classes and functions were put into fewer files. Other models, the trainer, the evaluator, the
  config system and the visualization were left out.
- `__init__.py` is new. Its `NanoDetPlus` replaces `OneStageDetector` and `NanoDetPlus`, with the
  settings of the original config files.
- `backbone.py`: no download of ImageNet weights, because the COCO weights include the backbone.
- `head.py`: the loss settings are plain dictionaries, `torch.meshgrid` gets its `indexing`
  argument, and `post_process` and `show_result` were left out.
- `assigner.py`: `AssignResult` only keeps its data, and the base class of the assigner was left out.
- Messages printed while a model is built were removed.

The dataset, the training loop and the detection are in `alchemydetect/core/backends/nanodet_backend.py`.
