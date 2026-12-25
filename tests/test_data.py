import json

import numpy as np
import pytest
import torch

from blikdet.data import AugmentConfig, CocoAnnotations, Shapes, TrainingSet, collate
from blikdet.evaluate import ValidationSet, score

STILL = dict(hue=0.0, saturation=0.0, value=0.0, translate=0.0, scale=0.0, flip_horizontal=0.0)


def pixel_boxes(image):
    """Настоящие границы красных и зелёных фигур по пикселям (RGB)."""
    difference = image[0].astype(int) - image[1]
    red, green = difference > 40, difference < -40  # ловит и сглаженные края
    found = {}
    for label, mask in enumerate((red, green)):
        y, x = np.nonzero(mask)
        if len(x):
            found[label] = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
    return found


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"flip_horizontal": 1.0},
        {"flip_vertical": 1.0},
        {"scale": 0.5, "translate": 0.3},
        {"degrees": 20.0, "shear": 8.0},
        {"perspective": 0.0007, "scale": 0.4, "translate": 0.2},
    ],
)
def test_boxes_follow_pixels(shapes_dataset, change):
    augment = AugmentConfig(**{**STILL, "mosaic": 0.0, **change})
    dataset = TrainingSet(CocoAnnotations(*shapes_dataset(12)), 320, augment)
    checked = 0
    for i in range(len(dataset)):
        torch.manual_seed(i)
        image, table = dataset[i]
        real = pixel_boxes(image.numpy())
        for label, *box in table.numpy():
            # фото увеличено до 2,4 раза: край размыт на один исходный пиксель
            np.testing.assert_allclose(box, real[int(label)], atol=2.5)
            checked += 1
    assert checked >= 12


def test_mosaic_boxes_cover_every_figure(shapes_dataset):
    """Сумма площадей рамок по маске: каждый цветной пиксель должен лежать в рамке своего класса."""
    augment = AugmentConfig(**{**STILL, "mosaic": 1.0, "scale": 0.3, "translate": 0.1, "copy_paste": 1.0})
    dataset = TrainingSet(CocoAnnotations(*shapes_dataset(12)), 320, augment)
    for i in range(len(dataset)):
        torch.manual_seed(i)
        image, table = dataset[i]
        image = image.numpy()
        for label, channel in ((0, 0), (1, 1)):
            mask = (image[channel] > 180) & (image[1 - channel] < 60)
            total = mask.sum()
            for _, x1, y1, x2, y2 in table.numpy()[table.numpy()[:, 0] == label]:
                mask[max(int(y1) - 3, 0) : int(y2) + 4, max(int(x1) - 3, 0) : int(x2) + 4] = False
            # остаться могут только обрезки объектов, отброшенные как слишком маленькие
            assert mask.sum() <= 0.1 * total + 60


def test_copy_paste_adds_objects(shapes_dataset):
    annotations = CocoAnnotations(*shapes_dataset(6))
    still = {**STILL, "mosaic": 1.0}

    def count(share):
        dataset = TrainingSet(annotations, 320, AugmentConfig(**still, copy_paste=share))
        torch.manual_seed(3)
        return sum(len(dataset[i][1]) for i in range(6))

    assert count(1.0) > count(0.0)


def test_mixup_joins_objects_and_collate_numbers_images(shapes_dataset):
    dataset = TrainingSet(CocoAnnotations(*shapes_dataset(4)), 160, AugmentConfig(**STILL, mosaic=0.0, mixup=1.0))
    images, targets = collate([dataset[0], dataset[1]])
    assert images.shape == (2, 3, 160, 160) and images.dtype == torch.uint8
    assert [(targets[:, 0] == k).sum().item() for k in (0, 1)] == [4, 4]


def test_annotations_skip_crowds_and_keep_empty_images(tmp_path):
    raw = {
        "images": [{"id": 5, "file_name": "b.png", "width": 50, "height": 40},
                   {"id": 2, "file_name": "a.png", "width": 50, "height": 40}],
        "categories": [{"id": 9, "name": "x"}, {"id": 4, "name": "y"}],
        "annotations": [
            {"image_id": 5, "category_id": 9, "bbox": [1, 2, 10, 20], "iscrowd": 0},
            {"image_id": 5, "category_id": 4, "bbox": [1, 2, 10, 20], "iscrowd": 1, "segmentation": {"counts": []}},
            {"image_id": 5, "category_id": 4, "bbox": [1, 2, 0, 20], "iscrowd": 0},
        ],
    }  # fmt: skip
    file = tmp_path / "a.json"
    file.write_text(json.dumps(raw))
    annotations = CocoAnnotations(file, tmp_path)
    assert annotations.names == ["y", "x"]
    assert len(annotations.shapes(0)) == 0
    shapes = annotations.shapes(1)
    assert shapes.labels.tolist() == [1]
    np.testing.assert_allclose(shapes.boxes(), [[1, 2, 11, 22]])


def test_perfect_detections_score_100(shapes_dataset):
    file, root = shapes_dataset(5)
    annotations = CocoAnnotations(file, root)
    rows = [[a["image_id"], *a["bbox"], 0.9, a["category_id"]] for a in json.loads(file.read_text())["annotations"]]
    assert score(annotations, np.array(rows, float))["mAP"] == 100
    assert score(annotations, np.zeros((0, 7)))["mAP"] == 0


def test_validation_batches_share_canvas(shapes_dataset):
    dataset = ValidationSet(CocoAnnotations(*shapes_dataset(9)), 320)
    batches = dataset.batches(4)
    assert sorted(i for b in batches for i in b) == list(range(9))
    for batch in batches:
        shapes = {tuple(dataset[i].image.shape) for i in batch}
        assert len(shapes) == 1 and all(s % 32 == 0 for s in shapes.pop()[1:])


def make_shapes(*objects):
    """Каждый объект — список контуров."""
    contours = [np.array(c, np.float32) for parts in objects for c in parts]
    return Shapes(
        np.arange(len(objects)),
        np.ones(len(objects), bool),
        np.concatenate(contours),
        np.repeat(np.arange(len(contours)), [len(c) for c in contours]),
        np.repeat(np.arange(len(objects)), [len(parts) for parts in objects]),
    )


def test_clipping_is_exact():
    square = [(0, 0), (4, 0), (4, 4), (0, 4)]
    shift = lambda x, y, k=1: [(x + k * a, y + k * b) for a, b in square]  # noqa: E731
    shapes = make_shapes(
        [shift(2, 3)],  # целиком внутри
        [shift(-2, 8)],  # выходит за два края
        [shift(20, 20)],  # целиком снаружи
        [shift(-5, -5, 10)],  # накрывает весь кадр, ни одной вершины внутри
        [shift(1, 1), shift(30, 1)],  # два куска, второй снаружи: рамка не должна тянуться к нему
        [[(5, -5), (10, 5), (0, 5)]],  # треугольник с вершиной над кадром
    ).clipped(10, 10)
    expected = [(2, 3, 6, 7), (0, 8, 2, 10), (0, 0, 0, 0), (0, 0, 10, 10), (1, 1, 5, 5), (0, 0, 10, 5)]
    np.testing.assert_allclose(shapes.boxes(), expected, atol=1e-5)
    kept = shapes.pick(np.array([0, 1, 0, 0, 1, 0], bool))
    assert kept.labels.tolist() == [1, 4]
    np.testing.assert_allclose(kept.boxes(), [expected[1], expected[4]], atol=1e-5)
