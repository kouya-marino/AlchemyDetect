"""Split a COCO dataset into train/validation sets by image.

Whole images are assigned to one side, never crops or tiles, so nothing from a
validation image can leak into training. Splits are stratified: classes found in
the fewest images are placed first, so rare classes are spread across folds as
evenly as possible. Images without annotations are spread evenly too.

This module only needs the standard library so it stays cheap to import and test.
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple, Optional

from alchemydetect.core.class_rules import apply_rules
from alchemydetect.core.dataset_filter import is_object, keep_images, select_usable_images


class PreparedData(NamedTuple):
    """Annotation files to train with, and lines for the log about what was left out."""

    train_json: str
    val_json: Optional[str]
    notes: list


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
    return keep_images(coco, {img["id"] for img in coco["images"]} - removed)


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
        if ann["image_id"] in classes_by_image and is_object(ann):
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
    return keep_images(coco, all_ids - set(val_ids)), keep_images(coco, all_ids & set(val_ids))


def prepare_training_data(
    train_json,
    output_dir,
    val_json=None,
    num_folds=0,
    fold=0,
    seed=0,
    exclude=(),
    use_unannotated=False,
    class_rules=None,
):
    """Choose the images to use, apply the optional split, and write the result to ``output_dir``.

    The original files are never changed. A file that needs no changes is used as it is.

    Args:
        train_json: COCO JSON with the training images.
        output_dir: Folder for the prepared JSON files.
        val_json: Optional separate validation JSON. Not used when splitting.
        num_folds: 0 for no split, otherwise the number of folds.
        fold: Index of the fold used for validation, starting at 0.
        seed: Seed for the split. The same seed gives the same folds.
        exclude: Image file names to leave out of training and validation.
        use_unannotated: Use images without annotations as clean images (see ``select_usable_images``).
        class_rules: Optional {class name: ClassRule} to train other classes than the labelled ones.
            An image that only has objects of left out classes is used without objects.

    Returns:
        PreparedData. Its ``val_json`` is None without validation data.

    Raises:
        ValueError: With a message for the user if the settings don't fit the data.
    """
    if num_folds and not 0 <= fold < num_folds:
        raise ValueError(f"Fold must be between 1 and {num_folds}")

    originals = {"train": _load(train_json)}
    if val_json and not num_folds:
        originals["val"] = _load(val_json)
    unknown = set(exclude).difference(*(_image_names(coco) for coco in originals.values()))
    if unknown:
        raise ValueError(f"Excluded images not found in the dataset: {', '.join(sorted(unknown))}")

    if "val" in originals and _class_ids(originals["train"]) != _class_ids(originals["val"]):
        raise ValueError("The training and validation files must have the same classes with the same ids")

    prepared, notes = {}, []
    for name, coco in originals.items():
        coco = exclude_images(coco, set(exclude) & _image_names(coco))
        prepared[name], reasons = select_usable_images(coco, use_unannotated)
        label = "Validation: " if name == "val" else ""
        notes += [label + reason for reason in reasons]
        if not prepared[name]["images"]:
            raise ValueError(f"No {'validation' if name == 'val' else 'training'} images are left to use")
    changed = set()
    if class_rules:
        for name, coco in prepared.items():
            prepared[name] = apply_rules(coco, class_rules)
            if prepared[name] is not coco:
                changed.add(name)
    if num_folds:
        val_ids = make_folds(prepared["train"], num_folds, seed)[fold]
        prepared["train"], prepared["val"] = split_coco(prepared["train"], val_ids)

    sources = {"train": train_json, "val": val_json}
    paths = {"train": None, "val": None}
    for name, coco in prepared.items():
        if name in originals and name not in changed and len(coco["images"]) == len(originals[name]["images"]):
            paths[name] = sources[name]
            continue
        path = Path(output_dir) / f"{name}_prepared.json"
        if path.resolve() in {Path(source).resolve() for source in sources.values() if source}:
            raise ValueError(f"{path} is one of the input files. Choose another output directory.")
        paths[name] = str(path)
    for name, path in paths.items():
        if path and path != sources[name]:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(prepared[name]), encoding="utf-8")
    return PreparedData(paths["train"], paths["val"], notes)


def _load(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _class_ids(coco):
    return {cat["id"]: cat["name"] for cat in coco["categories"]}


def _image_names(coco):
    """All names an image can be excluded by: its ``file_name`` and the last path component."""
    return {name for img in coco["images"] for name in (img["file_name"], Path(img["file_name"]).name)}
