from importlib import import_module

import pytest
from PIL import Image


@pytest.mark.parametrize("implementation", ["srgan", "esrgan"])
def test_dataset_preserves_rectangular_shape(tmp_path, implementation):
    dataset_module = import_module("implementations.{}.datasets".format(implementation))
    Image.new("RGB", (64, 32)).save(tmp_path / "sample.png")

    sample = dataset_module.ImageDataset(str(tmp_path), hr_shape=(32, 64))[0]

    assert (sample["hr"].shape, sample["lr"].shape) == ((3, 32, 64), (3, 8, 16))
