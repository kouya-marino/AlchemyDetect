"""Tests for checking the images before training."""

import pytest
from PIL import Image

from alchemydetect.core.image_check import ORIENTATION_TAG, check_images


def _check(tmp_path, stored=(60, 40), orientation=1, labelled=(60, 40)):
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    Image.new("RGB", stored).save(tmp_path / "a.jpg", exif=exif)
    return check_images({"images": [{"file_name": "a.jpg", "width": labelled[0], "height": labelled[1]}]}, tmp_path)


@pytest.mark.parametrize("orientation", [1, 9, 0])
def test_normal_photo(tmp_path, orientation):
    problems = _check(tmp_path, orientation=orientation)
    assert problems.error_message() is None and problems.question() is None


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
def test_quarter_turn(tmp_path, orientation):
    fits = _check(tmp_path, orientation=orientation, labelled=(40, 60))
    assert fits.error_message() is None and fits.question() is None
    stored = _check(tmp_path, orientation=orientation, labelled=(60, 40))
    assert stored.turned == ["a.jpg"] and "rotation tag" in stored.error_message()


@pytest.mark.parametrize("orientation, size", [(2, (60, 40)), (3, (60, 40)), (4, (60, 40)), (6, (50, 50))])
def test_the_size_cannot_tell(tmp_path, orientation, size):
    problems = _check(tmp_path, stored=size, orientation=orientation, labelled=size)
    assert problems.error_message() is None
    assert "1 photos" in problems.question() and "a.jpg" in problems.question()
    assert "Export Training Data" in problems.question()


def test_other_problems(tmp_path):
    assert _check(tmp_path, labelled=(99, 40)).wrong_size == ["a.jpg"]
    (tmp_path / "broken.jpg").write_text("not an image")
    images = [{"file_name": name, "width": 1, "height": 1} for name in ("broken.jpg", "1", "2", "3", "4", "5")]
    message = check_images({"images": images}, tmp_path).error_message()
    assert "5 image files were not found: 1, 2, 3 and 2 more" in message
    assert "1 image files can't be read: broken.jpg" in message


def test_images_without_a_labelled_size(tmp_path):
    Image.new("RGB", (5, 5)).save(tmp_path / "a.jpg")
    assert check_images({"images": [{"file_name": "a.jpg"}]}, tmp_path).error_message() is None
