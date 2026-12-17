"""Remove boxes that lie inside a stronger box of the same class.

Detectors often mark one large object with several boxes: one around all of it, and smaller ones
around parts of it. Their overlap, measured as intersection over union, is too small for the usual
removal of duplicates.
"""

import numpy as np

# Share of a box that has to lie inside a stronger one.
INSIDE_SHARE = 0.5


def boxes_to_keep(boxes, scores, classes):
    """Return the indices of the boxes to keep, in their original order.

    Only a box that is kept itself removes others. The best box of each class always stays, so the
    NG / OK verdict of an image doesn't change. A strong small box inside a weaker large one stays too.

    Args:
        boxes: N x 4 array of x1, y1, x2, y2.
        scores: N scores.
        classes: N class indices.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores, classes = np.asarray(scores), np.asarray(classes)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    free = np.ones(len(boxes), dtype=bool)
    keep = []
    for index in np.argsort(-scores, kind="stable"):
        if not free[index]:
            continue
        keep.append(int(index))
        free[index] = False
        top_left = np.maximum(boxes[index, :2], boxes[:, :2])
        bottom_right = np.minimum(boxes[index, 2:], boxes[:, 2:])
        shared = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
        free &= (classes != classes[index]) | (shared < INSIDE_SHARE * np.maximum(areas, 1e-6))
    return sorted(keep)


def remove_inner_boxes(instances):
    """Return Detectron2 ``Instances`` without the inner boxes and their masks."""
    keep = boxes_to_keep(instances.pred_boxes.tensor.numpy(), instances.scores.numpy(), instances.pred_classes.numpy())
    return instances[keep] if len(keep) < len(instances) else instances
