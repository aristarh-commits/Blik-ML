import json

import cv2
import numpy as np
import pytest
import torch

from blikdet import reference
from blikdet.reference import Reference, boundary, grade, inspect, learn, load_reference, regions, relate, select


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """Двенадцать похожих «изделий» и одно с пятном. Имена папок и файлов — кириллицей."""
    root = tmp_path_factory.mktemp("цех")
    rng = np.random.default_rng(0)

    def photo(path, spot=False):
        image = np.full((240, 320, 3), 60, np.uint8)
        cv2.circle(image, (160 + int(rng.integers(-3, 4)), 120), 80, (190, 190, 190), -1)
        if spot:
            cv2.rectangle(image, (190, 90), (215, 115), (0, 0, 255), -1)
        image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(cv2.imencode(".png", image)[1].tobytes())

    for k in range(12):
        photo(root / "годные" / f"{k}.png")
    photo(root / "проверка" / "а_годное.png")
    photo(root / "проверка" / "б_пятно.png", spot=True)
    torch.manual_seed(0)
    network = Reference(256).backbone  # случайных признаков хватает, чтобы заметить красное пятно
    torch.save(network.state_dict(), root / "backbone.pth")
    return root


@pytest.fixture(scope="module")
def model(folders):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reference, "BANK", 300)
        patch.setattr(reference, "CANDIDATES", 1500)
        return learn(folders / "годные", folders / "backbone.pth", folders / "m.pt", 0.01, 256)


def test_finds_the_spot_and_keeps_the_good_part(folders, model, tmp_path):
    report = inspect(load_reference(folders / "m.pt"), folders / "проверка", tmp_path)
    assert [row["решение"] for row in report] == ["годное", "брак"]
    draft = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    assert {a["image_id"] for a in draft["annotations"]} == {1}
    x, y, w, h = max(draft["annotations"], key=lambda a: a["score"])["bbox"]
    assert x < 202 < x + w and y < 102 < y + h  # середина пятна
    lines = (tmp_path / "report.csv").read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == "фото;решение;отклонение" and lines[2].startswith("б_пятно.png;брак;") and "," in lines[2]
    assert (tmp_path / "б_пятно.png").exists()


def test_saved_model_gives_the_same_grades(folders, model):
    image = reference.read_image(folders / "проверка" / "б_пятно.png")
    loaded = load_reference(folders / "m.pt")
    assert float(loaded.threshold) == float(model.threshold)
    with torch.inference_mode():
        first, second = (grade(m.compare(m.describe(image))) for m in (model, loaded))
    assert first == pytest.approx(second, rel=2e-3)  # память в файле округлена вдвое


def test_compare_is_the_distance_to_the_nearest_remembered_patch():
    model = Reference(256, bank=4)
    unit = torch.nn.functional.normalize(torch.randn(10, 2, 768, generator=torch.Generator().manual_seed(0)), dim=2)
    vectors = unit.flatten(1)
    model.bank = vectors[6:]
    heat = model.compare(vectors[:6].view(2, 3, -1))
    assert torch.allclose(heat.flatten(), torch.cdist(vectors[:6], vectors[6:]).amin(1), atol=1e-3)


def test_select_covers_every_cluster():
    centers = torch.eye(5, 200)
    points = centers.repeat_interleave(torch.tensor([500, 1, 1, 1, 1]), 0) + 1e-4 * torch.randn(504, 200)
    chosen = select(points, 5)
    assert len(set(points[chosen].argmax(1).tolist())) == 5
    assert select(points[:3], 5).tolist() == [0, 1, 2]


def test_regions_scale_to_the_photo():
    heat = np.zeros((4, 8))
    heat[1, 2:4], heat[3, 7] = 2.0, 3.0
    assert regions(heat, 1.0, 800, 200).tolist() == [[200, 50, 400, 100, 2, 0], [700, 150, 800, 200, 3, 0]]
    assert regions(heat, 5.0, 800, 200).shape == (0, 6)


def test_regions_hide_places_much_weaker_than_the_main_one():
    heat = np.zeros((4, 8))
    heat[0, 0], heat[2, 5] = 1.1, 3.0
    assert regions(heat, 1.0, 800, 400)[:, :4].tolist() == [[500, 200, 600, 300]]


@pytest.mark.parametrize(("photos", "expected"), [(30, 1 / 31), (100, 3 / 101), (250, 7 / 251)])
def test_boundary_keeps_the_promised_share_of_false_alarms(photos, expected):
    rng = np.random.default_rng(0)
    shares = [1 - boundary(rng.random(photos).tolist(), 0.03) for _ in range(4000)]
    assert np.mean(shares) == pytest.approx(expected, abs=0.002)


def test_one_bad_photo_among_good_ones_does_not_move_the_boundary():
    good = (1.25 + 0.05 * np.random.default_rng(0).standard_normal(30)).tolist()
    clean, spoiled = boundary(good, 0.03), boundary([*good, 1.9], 0.03)
    assert clean == max(good)
    assert spoiled < 1.5
    assert boundary([1.0] * 20, 0.03) == 1.0


def test_learn_names_the_odd_photo(folders, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(reference, "BANK", 300)
    monkeypatch.setattr(reference, "CANDIDATES", 1500)
    for source in [*(folders / "годные").iterdir(), folders / "проверка" / "б_пятно.png"]:
        (tmp_path / "годные").mkdir(exist_ok=True)
        (tmp_path / "годные" / source.name).write_bytes(source.read_bytes())
    learn(tmp_path / "годные", folders / "backbone.pth", tmp_path / "m.pt", 0.03, 256)
    printed = capsys.readouterr().out
    assert "б_пятно.png" in printed and "нужно хотя бы 33 фото" in printed


def test_training_photos_are_graded_as_if_unseen(folders, model):
    photos = [reference.read_image(p) for p in (folders / "годные").iterdir()]
    with torch.inference_mode():
        seen = [grade(model.compare(model.describe(photo))) for photo in photos]
    assert max(seen) < float(model.threshold)


def test_relate_forgives_places_that_always_differ():
    distances, numbers = torch.tensor([[0.4, 0.9], [0.4, 0.9]]), torch.tensor([[0, 1], [1, 0]])
    calm, restless = relate(distances, numbers, torch.tensor([0.1, 0.8])).tolist()
    assert calm == pytest.approx(4, abs=0.01) and restless == pytest.approx(0.5, abs=0.01)


def test_clear_errors(folders, tmp_path):
    with pytest.raises(ValueError, match="нужно хотя бы"):
        learn(folders / "проверка", folders / "backbone.pth", tmp_path / "m.pt")
    with pytest.raises(ValueError, match="делиться на 32"):
        Reference(900)
    torch.save({"kind": "dfine"}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="команда learn"):
        load_reference(tmp_path / "other.pt")
    torch.save({"kind": "reference", "model": {}}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="прежней версией"):
        load_reference(tmp_path / "old.pt")
