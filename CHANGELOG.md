# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [1.1.1] - 2026-12-17

### Changed
- YOLO26 models pad images to a square in the Inference tab and in the validation scores, like the
  exported models. The scores are now the same in the Inference and Deploy tabs. For images that
  aren't square, they can differ slightly from earlier versions.

### Fixed
- YOLO models could report boxes less than one pixel high or wide at the border of an image, from
  detections in the gray padding.

## [1.1.0] - 2026-12-17

### Added
- **Remove inner boxes** in the Inference and Deploy tabs: removes a box if at least half of it lies
  inside a stronger box of the same class, for large objects that get several boxes. Off by
  default. The NG / OK verdict and the validation scores don't change.

## [1.0.0] - 2026-12-17

### Added
- ONNX and TensorRT export for RF-DETR, YOLO26, YOLOv9, YOLOX and NanoDet-Plus models, with masks.
  The Deploy tab runs them without their training packages, also on tiles. The exported files
  contain no folder names or class names; those stay in the JSON files next to the model.

### Fixed
- `export_metadata.json` no longer says fp16 when the conversion failed and the fp32 model was kept.

## [0.11.0] - 2026-12-17

### Added
- **Changed copies** in the Train tab: adds copies of the training images with quarter turns, upside
  down, or with other brightness and contrast. This helps with few images. It works for every
  model type, with boxes and masks, and on tiles. Validation images are never changed.
- **Keep the best model** in the Train tab: the model is scored on the validation images during
  training, and the best one is kept instead of the last. **Stop early** ends the training when
  the scores stop improving. Both work for every model type, also with tiles.
- The Train tab checks all images before training. Missing or unreadable files, wrong sizes, and
  photos whose labels were made without applying the rotation tag of the camera give a clear
  message. For photos that are tagged as upside down or mirrored, it asks whether the labels fit:
  the size can't show it, and the model would silently learn from misplaced boxes.

### Fixed
- Ignore regions with RLE masks, as in the original COCO files, stopped the training on tiles.

### Changed
- Detectron2 trainings no longer save the model five times along the way, which took up to 2 GB.

## [0.10.0] - 2026-12-17

### Added
- NanoDet-Plus models for small devices, in four versions, for boxes. No extra install is needed:
  the model code is included, under its own Apache-2.0 license (`third_party/nanodet`).

## [0.9.0] - 2026-12-17

### Added
- YOLOv9 models in four sizes and YOLOX models in six sizes, for boxes. An optional install with
  `pip install "alchemydetect[libreyolo]"`, with permissive licenses (MIT and Apache-2.0).

## [0.8.0] - 2026-12-17

### Added
- YOLO26 models, an optional install with `pip install "alchemydetect[yolo26]"`: five sizes for
  boxes and five for masks. Ultralytics is licensed under AGPL-3.0, and the Train tab shows this.
  Its usage statistics, automatic installs and tracking integrations are switched off.
- Choosing a model also sets a batch size that suits it.

## [0.7.0] - 2026-12-17

### Added
- RF-DETR models (Apache-2.0), an optional install with `pip install "alchemydetect[rfdetr]"`:
  four sizes for boxes and six for masks. They work with tiles, validation scores, the NG / OK
  verdict, saved predictions and the device choice like the other models. Export comes later.
- Choosing a model sets a learning rate and image size that suit it.
- New models: Cascade R-CNN and Cascade Mask R-CNN (R50-FPN), and Faster R-CNN and
  Mask R-CNN with the larger X101-FPN backbone.

### Changed
- All models go through one interface (`core/backends`), and validation is the same code for all
  of them. `TrainProcess.start()` takes a `TrainJob`.

## [0.6.0] - 2026-12-17

### Added
- NG / OK verdict per image in the Inference and Deploy tabs, with the detections that caused it
  and totals for a folder. The NG classes and the suggested threshold come with the model, and
  the NG classes can be changed there. Saved predictions include the verdict.
- **Classes...** in the Train tab: train several classes as one or leave classes out, without
  changing the annotation file. Class groups saved by AlchemyAnnotate can be used directly.
- Classes can be marked as NG. Validation then also scores the NG / OK verdict per image, with
  missed NG images and false alarms, and suggests a score threshold.
- Device choice (Auto, GPU or CPU) in all four tabs. Choosing the GPU gives an error if it can't
  be used, instead of silently using the CPU.
- Tiles for small objects in large photos. The Train tab can cut training images into
  overlapping tiles, with or without the whole image. The settings are saved with the model in
  `model_info.json`, so validation, inference and exported models use the same tiles. Results are
  merged and shown for the whole image.
- **Image Size** in the Train tab: the short side that images are resized to, for training and
  inference. The default stays 800.
- Validation scores after training: objects found, missed and falsely detected, precision,
  recall and average precision per class, and the number of images with missed objects or
  false alarms. A validation set had no effect before.
- Clean images are used for training: images marked as clean in AlchemyAnnotate, and
  optionally all images without annotations. They were always dropped before.
- Images marked as to do or draft in AlchemyAnnotate are left out of training and validation.
- Train tab: hold out validation images from the training images. Whole images are split
  into folds with the classes spread evenly, and a seed makes the split repeatable.
- Train tab: an exclude list, a text file with image file names to leave out.
- **Save Predictions** in the Inference and Deploy tabs: writes the results of a run as a
  complete COCO JSON file (with scores, and masks when available) or as CSV. Images without
  detections are included, and boxes fit the image as stored, also for rotated photos.

### Changed
- Training on Linux loads images in worker processes, which is faster with large photos.
- CI: PyTorch and torchvision are installed from the version ranges in
  `requirements.txt`. The newest release broke the Detectron2 import.

### Fixed
- A model trained on a GPU could not be used in the Inference tab on a computer without one.
- Detectron2's messages appeared twice in the training log.
- Filling in only one of the two validation fields was silently ignored.
- Mask R-CNN failed after training had started if annotations had no masks. The Train tab
  now explains this before starting.
- The dataset summary logged when training starts is no longer wiped from the Train
  tab's log straight away.

## [0.5.1] - 2026-06-01

### Changed
- CI: disabled PyPI publish attestations (`attestations: false`) to avoid
  intermittent sigstore/Rekor 502 failures that aborted releases before upload.
- Expanded unit-test coverage: deploy-runtime postprocessing (`_build_instances`,
  `_map_roles`, `_preprocess`), the results-viewer navigation, the `SpawnProcess`
  base, and exporter edge cases.

## [0.5.0] - 2026-05-31

### Added
- Training progress bar in the Train tab — fills from 0 to max iterations as
  training advances (indeterminate while pretrained weights download), shown
  alongside the live log and loss plot.
- `docs/TensorRT.md`: steps for running the ONNX Deploy path on GPU with
  `onnxruntime-gpu` (CUDA/cuDNN version matching, CUDA 11.8 vs 12.x), plus a
  "Known limitation" note that two-stage detectors (Faster/Mask R-CNN) fail to
  build a TensorRT engine because their `RoiAlign` op needs an unregistered plugin.

### Fixed
- App crash (`QThread: Destroyed while thread is still running`) after running an
  image in the Deploy/Inference tabs — the worker thread was released from within
  its own `finished_all` slot before fully terminating. Tabs now wait for the
  thread to finish before dropping the reference, and workers always emit
  `finished_all` (via `finally`) so the UI re-enables even on a model-load error.
- Graceful shutdown: closing the app now stops the training/export child processes
  and awaits inference workers, so no GPU process is orphaned and no running
  QThread is destroyed at exit.
- fp16 ONNX export crashed (wrong `onnxconverter_common` API, then an invalid fp16
  graph for Detectron2 models). The fp16 pass is now fail-safe — it converts to a
  temp file, verifies it loads, and keeps the valid fp32 model otherwise;
  onnxruntime validation is non-fatal.
- TensorRT export keeps the intermediate ONNX fp32 (FP16 is applied only at the
  engine build, where it belongs).
- Stronger COCO dataset validation: rejects annotations referencing unknown
  categories or with malformed bboxes, and categories missing `id`/`name`.

### Changed
- Deduplicated the inference/deploy worker threads and the training/export
  spawn-process managers into shared base classes, and the two results-viewer tabs
  into a shared panel/navigation mixin.
- The GUI process no longer registers datasets when building a training config (the
  training child process does).
- Export metadata records the baked score threshold and (for TensorRT) the engine
  fp16/workspace; session logs are capped to the newest 20 files.
- Documented that loading a `.pth` runs `torch.load` (pickle) — load only models
  you trust.

## [0.4.2] - 2026-05-31

### Added
- `docs/TensorRT.md` — how the TensorRT export/runtime works plus exact install
  steps (pip wheels, manual tar/zip, Docker) for Linux and Windows.

### Changed
- CI/publish workflows bumped to Node.js 24-compatible action versions
  (`actions/checkout@v5`, `actions/setup-python@v6`, `actions/upload-artifact@v6`)
  ahead of GitHub's Node 20 removal.

## [0.4.1] - 2026-05-31

### Added
- The Inference and Deploy tabs now show the per-image detection time (and FPS)
  in the results side panel.
- The Deploy tab shows the active runtime provider (e.g. `onnxruntime —
  CPUExecutionProvider` / `CUDAExecutionProvider`, or `TensorRT`) so it's clear
  whether inference is running on CPU or GPU.
- The Export tab exposes the model's baked score threshold (default 0.05).
  Lower keeps the Deploy threshold slider flexible; set it to 0.5 to match the
  Detectron2 predictor's default for apples-to-apples comparisons.

### Fixed
- ONNX export mislabeled the traced `image_size` output (shape `(2,)`) as
  "classes" and gave it a duplicate name, so the Deploy tab crashed with
  "boolean index did not match indexed array" (the image-size tensor overwrote
  the real predicted classes). Output roles are now assigned by matching the
  detection count, with unique names and the image-size tensor ignored. Models
  exported before this fix should be re-exported; the Deploy runtime now
  substitutes defaults and logs a warning instead of crashing on them.

## [0.4.0] - 2026-05-31

### Added
- TensorRT export: when the `tensorrt` package is installed, the Export tab
  offers a TensorRT format that builds the ONNX first, then a `model.engine`
  (FP16 toggle + workspace-size option, dynamic-shape optimization profile).
  The Deploy tab can load and run `.engine` files via a TensorRT runtime
  (requires `tensorrt` + `pycuda`; experimental). TensorRT is gated behind a
  local install and never imported unless present.
- Deploy tab to run inference with exported ONNX models via `onnxruntime`
  (GPU provider used when available), independent of Detectron2's predictor.
  Loads `model.onnx` + its `export_metadata.json`, reproduces test-time resize,
  scales boxes back to the original image, and reuses the existing visualizer /
  detections table. Mask overlay is best-effort (experimental).
- Export tab to convert trained models to ONNX for faster deployment. Writes
  `model.onnx` plus the copied `config.yaml` / `class_names.json` and an
  `export_metadata.json` (records opset, input size, preprocessing params, and
  output tensor roles). Detection models export reliably; Mask R-CNN export is
  experimental. Install support with `pip install alchemydetect[export]`.
- `device` override parameter on `load_predictor` so model loading outside the
  GUI process (e.g. export) can target CPU/GPU based on local availability.
- Persistent session logging to a `logs/` directory (override with
  `ALCHEMYDETECT_LOG_DIR`). Training/export output and inference errors —
  including relayed worker tracebacks — are mirrored to a timestamped log file
  for post-hoc analysis. The active log path is shown in the status bar.

### Fixed
- ONNX export now fails fast with a clear "install alchemydetect[export]"
  message when the `onnx` package is missing, instead of a cryptic torch
  `OnnxExporterError` deep in the export call.
- Deploy tab now falls back to CPU cleanly when the onnxruntime CUDA provider
  can't load (e.g. `onnxruntime-gpu` installed without the CUDA 12 / cuDNN 9
  runtime), silencing the noisy provider error and logging the active provider.
- Class names now ordered by COCO category id to match Detectron2's contiguous
  class id mapping — previously predictions could be mislabeled when categories
  were not listed in ascending-id order
- Successful short training runs no longer occasionally report "error": the
  training process is now joined and its queue drained for in-flight terminal
  status messages before concluding
- Compute device (CUDA/CPU) is now selected in the training child process
  instead of the GUI process, so building a config no longer initializes a
  CUDA context in the GUI process

## [0.3.0] - 2026-04-05

### Added
- Dataset info display in Train tab (images, annotations, class count and names)
- GPU/CPU device indicator label in training UI
- Class name mapping saved during training (`class_names.json`)
- Inference shows class names instead of IDs in overlay and detections table

### Fixed
- Training process crash due to daemon subprocess restriction (set `daemon=False`)
- Dataloader `NUM_WORKERS` set to 0 to avoid nested multiprocessing on Windows
- Dataset registration in child process (fixes `alchemy_train` not found error)
- Config reconstruction using `merge_from_file` instead of missing `merge_from_string`
- GPU memory attribute name (`total_memory` not `total_mem`)

## [0.2.0] - 2026-04-04

### Added
- CI/CD pipeline with GitHub Actions (lint, test, build)
- Automated PyPI publishing on version tags
- Test suite with 23 tests covering core modules and GUI widgets
- pyproject.toml for modern Python packaging
- ruff for linting and formatting
- Pretrained weights download status indicator in training UI

## [0.1.0] - 2026-04-04

### Added
- Initial project structure with core, workers, and GUI modules
- Training tab with dataset selection, model picker, hyperparameter controls, live logs, and loss plot
- Inference tab with model loading, single image/folder inference, and result navigation
- Support for Faster R-CNN, RetinaNet (Object Detection) and Mask R-CNN (Instance Segmentation)
- COCO JSON dataset format support with validation
- Background training via multiprocessing to keep GUI responsive
- Model save/load functionality (.pth + config.yaml pair)
- Real-time loss plotting with pyqtgraph
