import json

import pytest
import torch

from blikdet.checkpoint import load_detector, load_matching, save
from blikdet.cli import main
from blikdet.data import AugmentConfig
from blikdet.dfine import DFine, DFineLearner, FineTune, select_top
from blikdet.predict import predict
from blikdet.split import split
from blikdet.train import DataConfig, load_recipe, train


@pytest.fixture
def recipe():
    return FineTune("n", epochs=2, batch=2, image_size=256, plain_epochs=1, augment=AugmentConfig(mosaic=0.5))


def quick(recipe, data, output, **options):
    return train(recipe, data, output, device="cpu", workers=0, **options)


def test_select_top_returns_pixels():
    logits = torch.full((1, 3, 2), -9.0)
    logits[0, 1, 1], logits[0, 2, 0] = 2.0, 1.0
    boxes = torch.tensor([[[0.5, 0.5, 1, 1], [0.5, 0.25, 0.2, 0.1], [0.1, 0.5, 0.2, 1]]])
    table = select_top({"pred_logits": logits, "pred_boxes": boxes}, (100, 200))[0]
    torch.testing.assert_close(table[0], torch.tensor([80, 20, 120, 30, torch.tensor(2.0).sigmoid(), 1]))
    torch.testing.assert_close(table[1], torch.tensor([0, 0, 40, 100, torch.tensor(1.0).sigmoid(), 0]))


def test_photos_without_objects_are_allowed():
    learner = DFineLearner(FineTune("n", image_size=256), 3)
    learner.model.train()
    images = torch.rand(2, 3, 256, 256)
    one = torch.tensor([[1.0, 2, 5, 5, 40, 50]])
    for table in (one, one[:0]):  # пустое одно фото, затем весь пакет
        learner.model.zero_grad()
        loss, _ = learner.loss(images, table)
        loss.backward()
        assert loss.isfinite()
        assert all(p.grad is None or p.grad.isfinite().all() for p in learner.model.parameters())


@pytest.mark.parametrize("image_size", [224, 650])
def test_unsuitable_image_size_is_explained(image_size):
    with pytest.raises(ValueError, match="размер входа"):
        DFine("n", 2, image_size)


def test_every_trainable_tensor_is_optimized_once():
    learner = DFineLearner(FineTune("s", learning_rate=1.0, backbone_lr_scale=0.5, class_lr_scale=10), 3)
    optimizer = learner.optimizer()
    rate = {id(p): (g["base_lr"], g["weight_decay"]) for g in optimizer.param_groups for p in g["params"]}
    trainable = {n: p for n, p in learner.model.named_parameters() if p.requires_grad}
    assert len(rate) == len(trainable) == sum(len(g["params"]) for g in optimizer.param_groups)
    for name, p in trainable.items():
        expected = 0.5 if "backbone" in name else 10.0 if "_score_head" in name else 1.0
        assert rate[id(p)] == (expected, 1e-4 if p.ndim > 1 else 0.0), name


def test_new_classes_start_from_average_object(tmp_path):
    source = DFine("n", 80)
    save({"kind": "dfine", "size": "n", "names": ["x"] * 80, "image_size": 640, "model": source.state_dict()},
         tmp_path / "coco.pt")  # fmt: skip
    learner = DFineLearner(FineTune("n", image_size=256), 3)
    learner.load(tmp_path / "coco.pt")
    old, new = source.network.decoder, learner.model.network.decoder
    for a, b in ((old.enc_score_head, new.enc_score_head), *zip(old.dec_score_head, new.dec_score_head)):
        torch.testing.assert_close(b.weight, a.weight.mean(0).expand(3, -1))
        torch.testing.assert_close(b.bias, a.bias.mean().expand(3))
    torch.testing.assert_close(old.dec_bbox_head[0].layers[0].weight, new.dec_bbox_head[0].layers[0].weight)


def test_finetune_resume_and_predict(shapes_dataset, recipe, tmp_path, monkeypatch):
    file, root = shapes_dataset(4)
    data = DataConfig(str(root), str(file), str(root), str(file))
    start = tmp_path / "coco.pt"
    torch.manual_seed(0)
    save({"kind": "dfine", "size": "n", "names": ["x"] * 80, "image_size": 640, "model": DFine("n").state_dict()}, start)
    missing = load_matching(DFine("n", 2, 256), start)
    assert missing and all("score_head" in n or "class_embed" in n for n in missing)

    quick(recipe, data, tmp_path / "whole", weights=start)
    import blikdet.train as module

    real = module.evaluate
    monkeypatch.setattr(module, "evaluate", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        quick(recipe, data, tmp_path / "parts", weights=start)
    assert not (tmp_path / "parts/last.pt").exists()
    calls = []
    monkeypatch.setattr(module, "evaluate", lambda *a: calls.append(1) or real(*a) if not calls else 1 / 0)
    with pytest.raises(ZeroDivisionError):
        quick(recipe, data, tmp_path / "parts", weights=start)
    monkeypatch.setattr(module, "evaluate", real)
    quick(recipe, data, tmp_path / "parts", resume=True)
    a, b = (torch.load(tmp_path / d / "last.pt", weights_only=True)["average"] for d in ("whole", "parts"))
    for key, value in a.items():
        assert value.isfinite().all(), key
        torch.testing.assert_close(value, b[key], msg=lambda m: f"{key}: {m}")

    model, names = load_detector(tmp_path / "whole/best.pt")
    assert (names, model.image_size) == (["rectangle", "octagon"], 256)
    result = predict(model.for_deployment(), names, root, tmp_path / "out", threshold=0.0)
    assert len(result["images"]) == 4 and (tmp_path / "out/0.png").exists()
    sizes = {i["id"]: (i["width"], i["height"]) for i in result["images"]}
    for a in result["annotations"]:
        x, y, w, h = a["bbox"]
        assert min(x, y, w, h) >= 0 and x + w <= sizes[a["image_id"]][0] + 0.2 and y + h <= sizes[a["image_id"]][1] + 0.2


def test_split_keeps_everything(shapes_dataset, tmp_path):
    file, _ = shapes_dataset(10)
    whole = json.loads(file.read_text())
    split(file, tmp_path / "a", 0.3)
    split(file, tmp_path / "b", 0.3)
    train_part, val_part = (json.loads((tmp_path / "a" / f"{n}.json").read_text()) for n in ("train", "val"))
    assert (len(train_part["images"]), len(val_part["images"])) == (7, 3)
    for part in (train_part, val_part):
        assert {a["image_id"] for a in part["annotations"]} == {i["id"] for i in part["images"]}
        assert part["categories"] == whole["categories"]
    ids = [a["id"] for p in (train_part, val_part) for a in p["annotations"]]
    assert sorted(ids) == sorted(a["id"] for a in whole["annotations"])
    assert (tmp_path / "a/val.json").read_text() == (tmp_path / "b/val.json").read_text()


def test_cyrillic_paths(shapes_dataset, tmp_path):
    import shutil

    from blikdet import Detector

    _, root = shapes_dataset(1)
    folder = tmp_path / "Мои фото"
    folder.mkdir()
    shutil.copy(root / "0.png", folder / "снимок.png")
    model = Detector("n", 2).eval()
    model.image_size = 64
    result = predict(model, ["болт", "гайка"], folder, tmp_path / "итог", 0.0)
    assert result["images"][0]["file_name"] == "снимок.png" and (tmp_path / "итог/снимок.png").exists()


@pytest.mark.parametrize("name", ["dfine-n", "dfine-s"])
def test_recipe_files(name):
    recipe = load_recipe(f"configs/{name}.toml")
    assert isinstance(recipe, FineTune) and recipe.size == name[-1]


def test_commands_need_no_extra_setup(shapes_dataset, tmp_path, monkeypatch, capsys):
    file, _ = shapes_dataset(5)
    monkeypatch.setattr("sys.argv", ["blikdet", "split", str(file), str(tmp_path / "parts")])
    main()
    assert "train: 4 фото" in capsys.readouterr().out
