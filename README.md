# AlchemyDetect

A desktop GUI application for training and running inference with Detectron2 models.

![AlchemyDetect](docs/app.jpg)

## Features

- **Train** object detection and instance segmentation models with a visual interface
- **Live monitoring** — real-time loss plot and training logs
- **Inference** on single images or entire folders with result visualization
- **Save predictions** as COCO JSON or CSV, to review them in an annotation tool or analyze them elsewhere
- **Model management** — save and load trained weights for later use
- **Export** trained models to ONNX or TensorRT for faster deployment
- **Deploy** — run exported ONNX/TensorRT models in-app, independent of Detectron2

## Supported Models

| Model | Task |
|-------|------|
| Faster R-CNN (R50-FPN, R101-FPN, X101-FPN) | Object Detection |
| Cascade R-CNN (R50-FPN) | Object Detection |
| RetinaNet (R50-FPN, R101-FPN) | Object Detection |
| Mask R-CNN (R50-FPN, R101-FPN, X101-FPN) | Instance Segmentation |
| Cascade Mask R-CNN (R50-FPN) | Instance Segmentation |

**RF-DETR** models need an extra install: `pip install "alchemydetect[rfdetr]"` (PyTorch 2.4 or newer).

| Model | Task | Image size |
|-------|------|------------|
| RF-DETR Nano, Small, Medium, Large | Object Detection | 384, 512, 576, 704 |
| RF-DETR Seg Nano, Small, Medium, Large, XLarge, 2XLarge | Instance Segmentation | 312 to 768 |

**YOLO26** models need an extra install too: `pip install "alchemydetect[yolo26]"`.

| Model | Task | Image size |
|-------|------|------------|
| YOLO26 Nano, Small, Medium, Large, XLarge | Object Detection | 640 |
| YOLO26 Seg Nano, Small, Medium, Large, XLarge | Instance Segmentation | 640 |

> **License:** YOLO26 uses [Ultralytics](https://ultralytics.com/license), which is under AGPL-3.0. AlchemyDetect
> itself stays under MIT and never installs it by default. If you give others software that includes it, or offer
> it as a service, you may have to publish your source code or buy a license from Ultralytics.

**YOLOv9 and YOLOX** models have permissive licenses (MIT and Apache-2.0) and need
`pip install "alchemydetect[libreyolo]"`.

| Model | Task | Image size |
|-------|------|------------|
| YOLOv9 Tiny, Small, Medium, Compact | Object Detection | 640 |
| YOLOX Nano, Tiny | Object Detection | 416 |
| YOLOX Small, Medium, Large, XLarge | Object Detection | 640 |

**NanoDet-Plus** models are made for small devices, with only 1.2 to 2.4 million parameters. They need no extra
install, but are weaker on small objects.

| Model | Task | Image size |
|-------|------|------------|
| NanoDet-Plus m, m-1.5x | Object Detection | 320, 416 |

RF-DETR and NanoDet-Plus squeeze every image to a square of the image size. Use tiles for small objects in large photos.

Cascade models refine their boxes in several steps, which gives more exact boxes. X101 is the largest
backbone: more accurate on COCO, but slower. It needs nearly 7 GB of GPU memory for a batch size of 2, and 4.5 GB
for 1, at the default image size.

## Quick Start

```bash
# Install dependencies (see INSTALL.md for detailed setup)
pip install -r requirements.txt

# Optional: RF-DETR models
pip install "alchemydetect[rfdetr]"

# Optional: YOLO26 models (AGPL-3.0 license)
pip install "alchemydetect[yolo26]"

# Optional: YOLOv9 and YOLOX models
pip install "alchemydetect[libreyolo]"

# Run the application
python main.py
```

## Device

Every tab has a **Device** setting. **Auto** uses an NVIDIA GPU if there is one, otherwise the CPU.
With **GPU**, you get an error if the GPU can't be used. Models trained on a GPU also run on the CPU.

## Dataset Format

AlchemyDetect uses **COCO JSON** format for training datasets. You need:
- A directory containing your training images
- A COCO-format JSON annotation file

### Photos with a rotation tag

Phones often store a photo turned and add a tag (EXIF orientation) that tells viewers to turn it back. Training
applies this tag, so the labels have to fit the photo as a normal image viewer shows it. The Train tab checks this
before training and tells you if the labels don't fit.

If they were made without applying the tag, train on copies of the photos without it. AlchemyAnnotate shows photos
as they are stored, so use its **File > Export Training Data...** with **Copy the photos** ticked.

## Usage

### Training
1. Open the **Train** tab
2. Select your training images directory and COCO JSON annotation file
3. Choose a model architecture from the dropdown
4. Set hyperparameters (learning rate, iterations, batch size, image size). A larger image size
   helps with small objects in large photos, but needs more GPU memory
5. Choose an output directory
6. Click **Start Training**
7. Monitor progress via the log viewer and loss plot

#### Validation split and exclude list
- **Split validation images from the training images** holds out one fold for validation instead
  of using separate validation files. Whole images are held out, and classes and images without
  annotations are spread evenly over the folds. The same seed always gives the same folds, so you
  can train once per fold and validate on every image.
- **Exclude List** is a text file with one image file name per line. Those images are left out of
  training and validation. Lines starting with `#` are comments.

#### Classes, groups and NG
**Classes...** shows every labelled class. It doesn't change your annotation files.

- **Train as**: classes with the same name here are trained as one class. Start with a few joined
  classes while you have few images, and split them later with the same labels. Empty means the class
  is skipped. **Use Class Groups** fills in the groups saved in the file (COCO `supercategory`).
- **NG**: an image is NG if a class marked NG is detected, otherwise it is OK.

With NG classes, the validation scores also show missed NG images and false alarms for several score
thresholds. The suggested threshold misses as few NG images as possible, and then gives as few false
alarms as possible. With few validation images, treat it as a starting point.

#### Tiles for large photos
Images are resized to the image size before training, so a small object in a large photo can become
too small to detect. **Cut large images into tiles** keeps it larger:

- Training images are cut into overlapping tiles, saved in the `tiles` folder of the output directory.
- **Also use the whole image** is needed to find objects that are larger than a tile.
- Validation, the Inference tab and exported models use the same tiles, and join the results for the
  whole image. Detection takes about as many times longer as there are tiles.

The tile settings are in `model_info.json`. Keep that file next to the model.

#### Validation scores
With validation images, the model is scored when training completes. The log shows per class:

- **Found, Missed, False**: labelled objects that were detected, labelled objects that were not, and
  detections without a matching object. Detections count from a score of 0.5, and must overlap
  the labelled box by at least half (IoU 0.5).
- **Precision**: how many detections are right. **Recall**: how many objects are found.
- **AP50, AP**: average precision over all score thresholds, for comparing models.

It also counts images with objects where nothing was detected, and images without objects where
something was. The output directory gets `validation_scores.json`, and `validation_predictions.json`
with all detections, including low scores, as a COCO file.

#### Changed copies for few images
**Changed copies per image** adds copies of each training image, with a random choice of the changes you allow:

- **Quarter turns** and **Upside down**: only if your objects can appear that way.
- **Brightness and contrast**: keep it small if colors tell your classes apart.

The copies are made before the training starts and deleted afterwards. With tiles, the tiles are copied. All model types
already mirror images from left to right by themselves, and some also change colors and size. With more images,
increase the iterations too. Validation images are never changed.

#### Best model and early stopping
With few images, a model can get worse again when it trains for too long. With validation images, you can:

- **Keep the best model**: the model is scored every few iterations, and the one with the best AP50 becomes the
  final model. The last one is saved as `model_last.pth`.
- **Stop early** when the scores have not improved for a number of checks.

Each check takes as long as detecting on all validation images. A model chosen this way scores a little better on
these validation images than on new ones, so keep some images apart if you need an honest final score.

#### Images without objects
Clean images teach the model what "nothing to find" looks like. Which images are used:

| Image | Used |
|---|---|
| With annotated objects | Yes |
| Marked as clean in AlchemyAnnotate | Yes |
| Marked as to do or draft in AlchemyAnnotate | No |
| No annotations and no status | Only with **Images without annotations are clean** switched on |

The training log shows how many images were left out and why.

**Ignore regions** (`iscrowd`) don't count as objects, and detections inside them don't count as false. But most models
still learn the area as background, so an object inside it teaches them the wrong thing. To avoid that, train on
the photo copies that AlchemyAnnotate exports with these regions painted over.

Your annotation files are never changed. The prepared copies are saved in the output directory as
`train_prepared.json` and `val_prepared.json`.

### Inference
1. Open the **Inference** tab
2. Click **Load Model** and select a trained `.pth` file (config.yaml will be auto-detected if in the same directory)
3. Adjust the confidence threshold
4. Click **Run on Image** or **Run on Folder**
5. Browse results using the navigation buttons
6. Optional: click **Save Predictions...** (see below)

**Remove inner boxes** removes a box if at least half of it lies inside a box of the same class with a higher score. It
helps if one large object gets several boxes, which happens most often on tiles. It is off by default, because small
objects can also lie inside large ones. The NG / OK verdict stays the same. The validation scores in the Train tab
are always calculated without it. The Deploy tab has the same option.

### NG / OK verdict
If the model has NG classes (see **Classes...** in the Train tab), each image gets a verdict:

- **NG** if a class marked NG is detected with a score above the threshold, otherwise **OK**. The
  detections that caused an NG are named next to it and red in the table.
- **NG Classes...** changes which classes count. **Use suggested** sets the threshold that worked best
  on the validation images.
- For a folder, the totals are shown. Images that could not be checked are counted separately and get
  no verdict.

### Saving predictions
**Save Predictions...** in the Inference and Deploy tabs saves all results of the last run:

- **COCO JSON**: a complete COCO file with a `score` per annotation. AlchemyAnnotate can import
  it as draft annotations. Masks are included when the model predicts them.
- **CSV**: one row per detection with class, score and box corners, in pixels.

With NG classes, both contain the verdict of each image.

Images without detections are included in both. Boxes and masks are written for the image as
stored on disk, so they fit your original annotations even when a photo has an EXIF rotation.
The default threshold of 0.5 hides doubtful detections. Run with about 0.1 if you want to
review them as drafts.

### Export (ONNX)
1. Install the export extra: `pip install alchemydetect[export]`
2. Open the **Export** tab
3. Click **Load Model...** and select a trained `.pth` file (config.yaml is auto-detected)
4. Choose **ONNX**, set the opset / input size / fp16 / dynamic-axes options
5. Pick an output directory and click **Export**
6. The output directory will contain `model.onnx`, the copied `config.yaml` /
   `class_names.json`, and an `export_metadata.json` describing the model

> RF-DETR, YOLO and NanoDet-Plus models are exported for the image size they were trained with, so the size,
> dynamic axes and score options don't apply to them. To run them in the Deploy tab, their training packages are not
> needed. TensorRT engines of these models have not been tested yet.
> YOLO26 scores can differ slightly between the Inference and Deploy tabs on images that aren't square, because the
> exported model pads them differently. Check the threshold in the tab you will use.
>
> Detection models (Faster R-CNN, RetinaNet) export reliably. Mask R-CNN
> (instance segmentation) export is **experimental**.
>
> ONNX export requires the `onnx` package — if you skip the `[export]` extra the
> Export tab will tell you to install it. **TensorRT** export appears as a format
> option only when the `tensorrt` package is installed (build the ONNX first,
> then a `model.engine`); install TensorRT manually to match your CUDA/cuDNN.

### Deploy (run exported models)
1. Open the **Deploy** tab
2. Click **Load Model...** and select an exported `model.onnx` or `model.engine`
   (its `export_metadata.json` must sit alongside it — produced by the Export tab)
3. Adjust the confidence threshold
4. Click **Run on Image** or **Run on Folder** and browse results

ONNX runs via `onnxruntime` (GPU provider used automatically when available);
`.engine` files run via a TensorRT runtime (requires `tensorrt` + `pycuda`).
Both are independent of Detectron2's predictor. The side panel shows the active
runtime provider and the per-image detection time so you can confirm whether
inference is on CPU or GPU.

> If exported ONNX/TensorRT inference seems slow, check the provider label — if
> it says `CPUExecutionProvider`, onnxruntime fell back to CPU (it needs a CUDA
> runtime matching your `onnxruntime-gpu` build). The real speedups come from GPU
> + TensorRT.

For how the TensorRT path works and exact install steps (Linux/Windows/Docker),
see [docs/TensorRT.md](docs/TensorRT.md).

## Logs

The app writes a timestamped session log to a `logs/` directory (set
`ALCHEMYDETECT_LOG_DIR` to change the location). Training/export output and
inference errors — including worker tracebacks — are mirrored there so you can
analyze issues after the fact. The active log path is shown in the status bar.

## Tech Stack

- **Python 3.10 or 3.11**
- **PyQt6** — Desktop GUI
- **Detectron2** — Object detection / instance segmentation
- **PyTorch** — Deep learning backend
- **pyqtgraph** — Real-time loss plotting

## Security

Loading a model `.pth` ultimately calls `torch.load`, which unpickles the file and
can execute arbitrary code. **Only load model weights you trained or otherwise
trust** — treat `.pth` files like executables. Exported `.onnx`/`.engine` files and
COCO/config files are loaded with safe parsers.

## License

[MIT](LICENSE)
