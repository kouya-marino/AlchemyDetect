"""Files shared by the YOLO backends: datasets in the YOLO format, and pretrained weights."""

import json
import os
import random
import shutil
from pathlib import Path


def cache_dir():
    """Folder for downloaded weights, next to those of PyTorch."""
    import torch

    path = Path(torch.hub.get_dir()) / "alchemydetect"
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_weights(url):
    """Download a weights file once and return its path."""
    import torch

    path = cache_dir() / url.rsplit("/", 1)[-1]
    if not path.exists():
        torch.hub.download_url_to_file(url, str(path), progress=False)
    return path


def write_dataset(job, dataset_dir, join_polygons=None, count=None):
    """Write the image folder and label files that YOLO packages expect.

    Args:
        job: TrainJob.
        dataset_dir: New folder for the files.
        join_polygons: For labels with masks: function that joins the polygons of one object to a
            single outline, because a label can only have one. None for labels with boxes.
        count: Number of training images to list. With more than there are, images are repeated in
            random order; with fewer, a random choice is used. None lists every image once.

    Returns:
        (number of training images, path of the dataset description).
    """
    from alchemydetect.core.dataset_filter import is_object

    coco = json.loads(Path(job.train_json).read_text(encoding="utf-8"))
    categories = sorted(coco["categories"], key=lambda cat: cat["id"])
    class_index = {cat["id"]: i for i, cat in enumerate(categories)}
    by_image = {}
    for ann in coco["annotations"]:
        if is_object(ann):
            by_image.setdefault(ann["image_id"], []).append(ann)

    images_dir, labels_dir = dataset_dir / "images" / "train", dataset_dir / "labels" / "train"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    files, sample = [], None
    for number, img in enumerate(_choose(coco["images"], count), start=1):
        source = Path(job.train_images, img["file_name"]).resolve()
        target = images_dir / f"{number:06d}{source.suffix.lower()}"  # unique, whatever the folders
        _link_or_copy(source, target)
        files.append(str(target))
        lines = [
            line
            for ann in by_image.get(img["id"], [])
            for line in _label_lines(ann, class_index[ann["category_id"]], img["width"], img["height"], join_polygons)
        ]
        (labels_dir / f"{number:06d}.txt").write_text("\n".join(lines), encoding="utf-8")
        if lines and sample is None:
            sample = str(target)

    # The packages insist on validation images. Its scores are not used, so one image is enough.
    (dataset_dir / "train.txt").write_text("\n".join(files), encoding="utf-8")
    (dataset_dir / "val.txt").write_text(sample or files[0], encoding="utf-8")
    data_file = dataset_dir / "data.yaml"
    data = {
        "path": str(dataset_dir),
        "train": "train.txt",
        "val": "val.txt",
        "nc": len(categories),
        "names": {i: cat["name"] for i, cat in enumerate(categories)},
    }
    data_file.write_text(json.dumps(data), encoding="utf-8")  # JSON is valid YAML
    return len(files), data_file


def _choose(images, count):
    """Return ``count`` images, using each one equally often where possible."""
    if count is None:
        return images
    rng = random.Random(0)
    chosen = []
    while len(chosen) < count:
        chosen += rng.sample(images, min(len(images), count - len(chosen)))
    return chosen


def _link_or_copy(source, target):
    """Avoid a second copy of the images where the file system allows it."""
    for link in (os.symlink, os.link):
        try:
            return link(source, target)
        except OSError:
            continue
    shutil.copyfile(source, target)


def _label_lines(ann, class_index, width, height, join_polygons=None):
    """Return the label lines of an object: class, then the box or outline relative to the image size.

    Ultralytics, for one, skips a whole image if one coordinate is outside of it, so they are clipped.
    """
    x, y, w, h = ann["bbox"]
    left, top, right, bottom = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if right <= left or bottom <= top:
        return []
    if join_polygons is None:
        center_x, center_y = (left + right) / 2 / width, (top + bottom) / 2 / height
        return [
            f"{class_index} {center_x:.6f} {center_y:.6f} {(right - left) / width:.6f} {(bottom - top) / height:.6f}"
        ]
    if isinstance(ann["segmentation"], dict):
        raise ValueError("YOLO models need masks stored as polygons, but this dataset has RLE masks")
    points = join_polygons([polygon for polygon in ann["segmentation"] if len(polygon) >= 6])
    if not points:
        return []
    limits = (width, height)
    values = " ".join(f"{min(max(value / limits[i % 2], 0), 1):.6f}" for i, value in enumerate(points))
    return [f"{class_index} {values}"]
