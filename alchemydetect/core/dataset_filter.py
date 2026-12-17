"""Choose which images of a COCO dataset are used for training and validation.

An image without annotations is either a checked, clean image or one nobody has looked at yet.
AlchemyAnnotate tells them apart with a status per image. For files without a status, the
user decides.

This module only uses the standard library so it stays cheap to import and test.
"""

from collections import Counter

STATUS_KEY = "alchemyannotate_status"
IGNORE_KEY = "alchemyannotate_ignore"
FINISHED_STATUSES = ("has_boxes", "clean")


def is_object(annotation):
    """Whether an annotation marks an object, not a crowd or ignore region."""
    return not annotation.get("iscrowd") and not annotation.get(IGNORE_KEY)


def keep_images(coco, image_ids):
    """Copy ``coco`` keeping only the given images and their annotations."""
    subset = dict(coco)
    subset["images"] = [img for img in coco["images"] if img["id"] in image_ids]
    subset["annotations"] = [ann for ann in coco["annotations"] if ann["image_id"] in image_ids]
    return subset


def select_usable_images(coco, use_unannotated=False):
    """Leave out unfinished images, and images without objects that are not known to be clean.

    Args:
        coco: COCO dict. It is not changed.
        use_unannotated: Treat images without objects and without a status as clean images.

    Returns:
        (coco, notes): the filtered copy, and one line for the log per reason images were left out.
    """
    with_objects = {ann["image_id"] for ann in coco["annotations"] if is_object(ann)}
    kept, left_out = set(), Counter()
    for img in coco["images"]:
        status = img.get(STATUS_KEY)
        if status is not None and status not in FINISHED_STATUSES:
            left_out["not finished in the annotation tool"] += 1
        elif img["id"] in with_objects or status == "clean" or use_unannotated:
            kept.add(img["id"])
        else:
            left_out["without annotations"] += 1
    notes = [f"Left out {count} images {reason}" for reason, count in left_out.items()]
    clean = len(kept - with_objects)
    if clean:
        notes.append(f"Using {clean} images without objects as clean examples")
    return keep_images(coco, kept), notes


def count_objects_without_mask(coco):
    """Number of objects that a model with masks could not be trained on."""
    return sum(1 for ann in coco["annotations"] if is_object(ann) and not ann.get("segmentation"))
