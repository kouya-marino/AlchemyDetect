"""Split a COCO dataset into train/validation sets by image.

Whole images are assigned to one side, never crops or tiles, so nothing from a
validation image can leak into training. Splits are stratified: classes found in
the fewest images are placed first, so rare classes are spread across folds as
evenly as possible. Images without annotations are spread evenly too.

This module only uses the standard library so it stays cheap to import and test.
"""

import json
import random
from collections import defaultdict
from pathlib import Path


def parse_exclude_list(text):
    """Parse excluded image file names: one per line, '#' starts a comment line."""
    names = (line.strip() for line in text.splitlines())
    return {name for name in names if name and not name.startswith("#")}


def exclude_images(coco, names):
    """Return a copy of ``coco`` without the named images or their annotations.

    Names match either the full ``file_name`` or its last path component.

    Raises:
        ValueError: If a name matches no image, so a typo can't silently leave an
            unwanted image in the dataset.
    """
    names = set(names)
    removed, matched = set(), set()
    for img in coco["images"]:
        hits = names & {img["file_name"], Path(img["file_name"]).name}
        if hits:
            removed.add(img["id"])
            matched |= hits
    if names - matched:
        raise ValueError(f"Excluded images not found in the dataset: {', '.join(sorted(names - matched))}")
    return _subset(coco, {img["id"] for img in coco["images"]} - removed)


def make_folds(coco, num_folds, seed=0):
    """Assign every image to exactly one of ``num_folds`` stratified folds.

    Returns:
        List of sets of image ids, one per fold. The same seed gives the same folds.

    Raises:
        ValueError: If there are fewer than 2 folds or fewer images than folds.
    """
    image_ids = sorted(img["id"] for img in coco["images"])
    if num_folds < 2:
        raise ValueError("At least 2 folds are needed")
    if len(image_ids) < num_folds:
        raise ValueError(f"Cannot split {len(image_ids)} images into {num_folds} folds")
    random.Random(seed).shuffle(image_ids)

    classes_by_image = {image_id: set() for image_id in image_ids}
    for ann in coco["annotations"]:
        if ann["image_id"] in classes_by_image:
            classes_by_image[ann["image_id"]].add(ann["category_id"])

    images_per_class = defaultdict(int)
    for classes in classes_by_image.values():
        for cls in classes or {None}:  # None stands for "no annotations"
            images_per_class[cls] += 1

    folds = [set() for _ in range(num_folds)]
    counts = [defaultdict(int) for _ in range(num_folds)]
    unassigned = list(image_ids)
    for cls in sorted(images_per_class, key=lambda c: (images_per_class[c], str(c))):
        members = [i for i in unassigned if cls in (classes_by_image[i] or {None})]
        for image_id in members:
            target = min(range(num_folds), key=lambda f: (counts[f][cls], len(folds[f]), f))
            folds[target].add(image_id)
            for c in classes_by_image[image_id] or {None}:
                counts[target][c] += 1
        unassigned = [i for i in unassigned if i not in set(members)]
    return folds


def split_coco(coco, val_ids):
    """Return ``(train, val)`` COCO dicts. Both keep the full category list."""
    all_ids = {img["id"] for img in coco["images"]}
    return _subset(coco, all_ids - set(val_ids)), _subset(coco, all_ids & set(val_ids))


def prepare_training_data(train_json, output_dir, val_json=None, num_folds=0, fold=0, seed=0, exclude=()):
    """Apply the exclude list and the optional split, and write the result to ``output_dir``.

    The original files are never changed. If there is nothing to do, their paths are returned as they are.

    Args:
        train_json: COCO JSON with the training images.
        output_dir: Folder for the prepared JSON files.
        val_json: Optional separate validation JSON. Not used when splitting.
        num_folds: 0 for no split, otherwise the number of folds.
        fold: Index of the fold used for validation, starting at 0.
        seed: Seed for the split. The same seed gives the same folds.
        exclude: Image file names to leave out of training and validation.

    Returns:
        (train_json_path, val_json_path). The second one is None without validation data.

    Raises:
        ValueError: With a message for the user if the settings don't fit the data.
    """
    if num_folds and not 0 <= fold < num_folds:
        raise ValueError(f"Fold must be between 1 and {num_folds}")
    if not num_folds and not exclude:
        return train_json, val_json

    train = _load(train_json)
    val = _load(val_json) if val_json and not num_folds else None
    unknown = set(exclude) - _image_names(train) - (_image_names(val) if val else set())
    if unknown:
        raise ValueError(f"Excluded images not found in the dataset: {', '.join(sorted(unknown))}")

    train = exclude_images(train, set(exclude) & _image_names(train))
    if num_folds:
        train, val = split_coco(train, make_folds(train, num_folds, seed)[fold])
    elif val:
        val = exclude_images(val, set(exclude) & _image_names(val))
    if not train["images"]:
        raise ValueError("No training images are left after applying the exclude list")

    sources = {Path(path).resolve() for path in (train_json, val_json) if path}
    paths = []
    for name, part in (("train_prepared.json", train), ("val_prepared.json", val)):
        if part is None:
            paths.append(None)
            continue
        path = Path(output_dir) / name
        if path.resolve() in sources:
            raise ValueError(f"{path} is one of the input files. Choose another output directory.")
        paths.append(path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for path, part in zip(paths, (train, val)):
        if path:
            path.write_text(json.dumps(part), encoding="utf-8")
    return tuple(str(path) if path else None for path in paths)


def _load(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _image_names(coco):
    """All names an image can be excluded by: its ``file_name`` and the last path component."""
    return {name for img in coco["images"] for name in (img["file_name"], Path(img["file_name"]).name)}


def _subset(coco, image_ids):
    """Copy ``coco`` keeping only the given images and their annotations."""
    subset = dict(coco)
    subset["images"] = [img for img in coco["images"] if img["id"] in image_ids]
    subset["annotations"] = [ann for ann in coco["annotations"] if ann["image_id"] in image_ids]
    return subset
