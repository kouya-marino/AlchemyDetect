"""Train on other classes than the labelled ones, without changing the labels.

Each labelled class gets a rule: the class it is trained as, and whether it makes an image NG.
Several classes can be trained as one, for example to start with few images per class.
"""

from dataclasses import dataclass

from .dataset_filter import is_object


@dataclass(frozen=True)
class ClassRule:
    """``train_as`` is the class name to train, or an empty string to leave the class out."""

    train_as: str
    is_ng: bool = False


def labelled_classes(coco):
    """Class names by ascending category id, the order Detectron2 uses."""
    return [cat["name"] for cat in sorted(coco["categories"], key=lambda cat: cat["id"])]


def default_rules(coco):
    """Train every class as labelled."""
    return {name: ClassRule(name) for name in labelled_classes(coco)}


def class_groups(coco):
    """Return {class name: group} from the COCO ``supercategory``, or the class itself without one."""
    return {cat["name"]: cat.get("supercategory") or cat["name"] for cat in coco["categories"]}


def count_labels(coco):
    """Return {class name: number of labelled objects}."""
    names = {cat["id"]: cat["name"] for cat in coco["categories"]}
    counts = dict.fromkeys(labelled_classes(coco), 0)
    for ann in coco["annotations"]:
        counts[names[ann["category_id"]]] += is_object(ann)
    return counts


def check_rules(rules):
    """Raise ValueError if the rules contradict each other."""
    if not any(rule.train_as for rule in rules.values()):
        raise ValueError("At least one class must be trained")
    verdicts = {}
    for rule in rules.values():
        if rule.train_as and verdicts.setdefault(rule.train_as, rule.is_ng) != rule.is_ng:
            raise ValueError(f'All classes trained as "{rule.train_as}" must be either NG or OK')


def ng_class_names(rules):
    """Names of the trained classes that make an image NG, or None if there are none."""
    return list(dict.fromkeys(rule.train_as for rule in rules.values() if rule.train_as and rule.is_ng)) or None


def apply_rules(coco, rules):
    """Return ``coco`` with the classes to train. It is returned as it is if no class changes.

    Ignore regions stay, also those of classes that are left out.

    Raises:
        ValueError: If the rules contradict each other or don't cover every class.
    """
    check_rules(rules)
    names = labelled_classes(coco)
    missing = [name for name in names if name not in rules]
    if missing:
        raise ValueError(f"No class setting for: {', '.join(missing)}")
    if all(rules[name].train_as == name for name in names):
        return coco

    trained = list(dict.fromkeys(rules[name].train_as for name in names if rules[name].train_as))
    ids = {name: i for i, name in enumerate(trained, start=1)}
    new_ids = {cat["id"]: ids.get(rules[cat["name"]].train_as) for cat in coco["categories"]}
    annotations = []
    for ann in coco["annotations"]:
        new_id = new_ids[ann["category_id"]] or (None if is_object(ann) else 1)
        if new_id:
            annotations.append({**ann, "category_id": new_id})
    return {**coco, "categories": [{"id": i, "name": name} for name, i in ids.items()], "annotations": annotations}
