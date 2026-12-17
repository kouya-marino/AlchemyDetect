"""NG / OK verdict per image: an image is NG if it has a detection of an NG class.

A shared threshold decides which detections count. ``class_thresholds`` can override it for
single classes.
"""

# Grid for the suggested threshold. Detectron2 models report nothing below a score of 0.05.
_THRESHOLDS = [i / 100 for i in range(5, 100)]


def ng_detections(classes, scores, ng_classes, threshold, class_thresholds=None):
    """Return the indices of the detections that make an image NG, best score first.

    Args:
        classes: Class name per detection.
        scores: Score per detection.
        ng_classes: Names of the classes that make an image NG.
        threshold: Score from which a detection counts.
        class_thresholds: Optional {class name: threshold} for classes with their own threshold.
    """
    limits = class_thresholds or {}
    hits = [
        i
        for i, (name, score) in enumerate(zip(classes, scores))
        if name in ng_classes and score >= limits.get(name, threshold)
    ]
    return sorted(hits, key=lambda i: -scores[i])


def count_errors(ng_scores, ok_scores, threshold):
    """Return (missed NG images, false alarms) at a threshold.

    Args:
        ng_scores: Best score of an NG class per NG image, 0 without a detection.
        ok_scores: The same per OK image.
    """
    return sum(score < threshold for score in ng_scores), sum(score >= threshold for score in ok_scores)


def threshold_options(ng_scores, ok_scores):
    """List the useful thresholds: for each number of missed NG images, the fewest false alarms.

    Sorted by missed NG images, so the first one is the suggestion: it misses as few NG images as
    possible, and then has as few false alarms as possible. Where a range of thresholds gives the
    same result, its middle is used. Empty without both NG and OK images.
    """
    if not ng_scores or not ok_scores:
        return []
    ranges = {}
    for threshold in _THRESHOLDS:
        ranges.setdefault(count_errors(ng_scores, ok_scores, threshold), []).append(threshold)
    options = []
    for (missed, false_alarms), thresholds in sorted(ranges.items()):
        if not options or false_alarms < options[-1]["false_alarms"]:
            middle = thresholds[len(thresholds) // 2]
            options.append({"threshold": middle, "missed_ng": missed, "false_alarms": false_alarms})
    return options
