"""Check before training that the images fit their annotation file.

Phones often store a photo turned and add a tag (EXIF orientation) that tells viewers to turn it
back. Training applies this tag. Labels made without applying it are then in the wrong place: a
quarter turn shows in the image size, but a half turn or a mirrored photo does not.
"""

from dataclasses import dataclass, field
from pathlib import Path

ORIENTATION_TAG = 274

# The copies show the photo as it is stored, which is what these labels were made on.
_USE_COPIES = (
    "Train on copies without the tag. In AlchemyAnnotate, use File > Export Training Data... with "
    '"Copy the photos" ticked'
)


@dataclass
class ImageProblems:
    """Names of the images with a problem, by kind."""

    missing: list = field(default_factory=list)
    unreadable: list = field(default_factory=list)
    turned: list = field(default_factory=list)  # labels fit the stored image, not the turned one
    wrong_size: list = field(default_factory=list)
    unclear: list = field(default_factory=list)  # has a tag, but the size can't tell what the labels fit

    def error_message(self):
        """Explain the problems that make training impossible, or return None."""
        parts = [
            (self.missing, "{} image files were not found"),
            (self.unreadable, "{} image files can't be read"),
            (
                self.turned,
                "{} photos have a rotation tag, but their labels were made without applying it. " + _USE_COPIES,
            ),
            (self.wrong_size, "{} images have another size than the annotation file says"),
        ]
        lines = [f"{text.format(len(names))}: {_examples(names)}" for names, text in parts if names]
        return "\n\n".join(lines) or None

    def question(self):
        """Ask about the photos where only the user can know whether the labels fit, or return None."""
        if not self.unclear:
            return None
        return (
            f"{len(self.unclear)} photos have a tag that turns them upside down or mirrors them: "
            f"{_examples(self.unclear)}\n\nTraining applies this tag. If the labels were made in a program that "
            "ignores it, the boxes are in the wrong place, and the model learns from wrong examples.\n\n"
            "Do the labels fit the photos as a normal image viewer shows them?\n\n"
            f"If not: {_USE_COPIES}."
        )


def check_images(coco, image_root, problems=None):
    """Compare the images of a COCO dict with their files. Only reads the start of each file.

    Args:
        coco: COCO dict.
        image_root: Folder of the images.
        problems: ImageProblems to add to, for checking several files together.
    """
    from PIL import Image

    problems = problems or ImageProblems()
    for img in coco["images"]:
        name = img["file_name"]
        path = Path(image_root, name)
        if not path.is_file():
            problems.missing.append(name)
            continue
        try:
            with Image.open(path) as image:
                stored = image.size
                orientation = image.getexif().get(ORIENTATION_TAG, 1)
        except OSError:
            problems.unreadable.append(name)
            continue
        if "width" not in img or "height" not in img:
            continue
        labelled = (img["width"], img["height"])
        quarter_turn = orientation in (5, 6, 7, 8)
        shown = stored[::-1] if quarter_turn else stored
        if labelled != shown:
            (problems.turned if labelled == stored else problems.wrong_size).append(name)
        elif orientation in (2, 3, 4) or (quarter_turn and stored[0] == stored[1]):
            problems.unclear.append(name)
    return problems


def _examples(names, count=3):
    rest = len(names) - count
    return ", ".join(names[:count]) + (f" and {rest} more" if rest > 0 else "")
