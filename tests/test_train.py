import json

import pytest
import torch

from blikdet.data import AugmentConfig
from blikdet.checkpoint import load_detector, load_matching
from blikdet.train import DataConfig, Recipe, train


@pytest.fixture
def setup(shapes_dataset):
    file, root = shapes_dataset(4)
    data = DataConfig(str(root), str(file), str(root), str(file))
    recipe = Recipe("n", epochs=3, batch=2, image_size=64, plain_epochs=1, augment=AugmentConfig(mixup=0.5))
    return recipe, data


def quick(recipe, data, output, **options):
    return train(recipe, data, output, device="cpu", workers=0, **options)


def test_resume_repeats_uninterrupted_run(setup, tmp_path, monkeypatch):
    recipe, data = setup
    quick(recipe, data, tmp_path / "whole")
    saved = torch.load(tmp_path / "whole/last.pt", weights_only=True)
    assert saved["updates"] == 3  # градиент копится до конца эпохи, шаг оптимизатора — один на эпоху
    assert saved["optimizer"]["state"]

    import blikdet.train as module

    real, calls = module.evaluate, []

    def stop_after_second(*args):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(module, "evaluate", stop_after_second)
    with pytest.raises(KeyboardInterrupt):
        quick(recipe, data, tmp_path / "parts")
    monkeypatch.setattr(module, "evaluate", real)
    quick(recipe, data, tmp_path / "parts", resume=True)

    a, b = (torch.load(tmp_path / d / "last.pt", weights_only=True) for d in ("whole", "parts"))
    assert a["epoch"] == b["epoch"] == 2
    for name in ("model", "average"):
        for key, value in a[name].items():
            torch.testing.assert_close(value, b[name][key], msg=lambda m: f"{name}.{key}: {m}")
    log = [json.loads(line)["epoch"] for line in (tmp_path / "parts/metrics.jsonl").read_text().splitlines()]
    assert log == [1, 2, 3]


def test_does_not_overwrite_finished_run(setup, tmp_path):
    recipe, data = setup
    (tmp_path / "last.pt").touch()
    with pytest.raises(FileExistsError):
        quick(recipe, data, tmp_path)


def test_weights_transfer_between_class_sets(setup, tmp_path):
    from blikdet import Detector

    recipe, data = setup
    quick(Recipe("n", epochs=1, batch=2, image_size=64, plain_epochs=0), data, tmp_path)
    # лучшие веса появляются, даже если точность пока нулевая
    model, names = load_detector(tmp_path / "best.pt")
    assert names == ["rectangle", "octagon"]
    other = Detector("n", 5)
    missing = load_matching(other, tmp_path / "best.pt")
    assert missing and all("class_branch" in name for name in missing)
    torch.testing.assert_close(other.state_dict()["backbone.stem.0.conv.weight"],
                               model.state_dict()["backbone.stem.0.conv.weight"])  # fmt: skip
