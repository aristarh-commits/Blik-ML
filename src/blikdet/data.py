"""Чтение разметки в формате COCO и аугментации.

Объект хранится как набор контуров. После поворотов, сдвигов и обрезки рамка заново строится
по видимой части контуров, поэтому остаётся плотной. Если контура нет, его заменяют углы рамки.
"""

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

FILL = 114  # серый фон полей
cv2.setNumThreads(0)  # параллельность даёт DataLoader


@dataclass(frozen=True)
class AugmentConfig:
    mosaic: float = 1.0  # вероятность склейки четырёх изображений
    mixup: float = 0.0  # вероятность наложить вторую склейку
    copy_paste: float = 0.0  # доля объектов, которые копируются зеркально на свободное место
    scale: float = 0.5  # масштаб от 1-scale до 1+scale
    translate: float = 0.1
    degrees: float = 0.0
    shear: float = 0.0
    perspective: float = 0.0
    flip_horizontal: float = 0.5
    flip_vertical: float = 0.0
    hue: float = 0.015
    saturation: float = 0.7
    value: float = 0.4
    swap_channels: float = 0.0  # вероятность поменять местами красный и синий


@dataclass
class Shapes:
    """Объекты одного изображения. Объект состоит из одного или нескольких замкнутых контуров."""

    labels: np.ndarray  # (N,)
    exact: np.ndarray  # (N,), есть настоящий контур, а не только рамка
    vertices: np.ndarray  # (V, 2), вершины всех контуров подряд
    part: np.ndarray  # (V,), номер контура вершины, по возрастанию
    owner: np.ndarray  # (P,), номер объекта для каждого контура, по возрастанию

    def __len__(self) -> int:
        return len(self.labels)

    @classmethod
    def join(cls, items: list["Shapes"]) -> "Shapes":
        objects = np.cumsum([0] + [len(s) for s in items[:-1]])
        parts = np.cumsum([0] + [len(s.owner) for s in items[:-1]])
        return cls(
            np.concatenate([s.labels for s in items]),
            np.concatenate([s.exact for s in items]),
            np.concatenate([s.vertices for s in items]),
            np.concatenate([s.part + start for s, start in zip(items, parts)]),
            np.concatenate([s.owner + start for s, start in zip(items, objects)]),
        )

    def moved(self, vertices: np.ndarray) -> "Shapes":
        return dataclasses.replace(self, vertices=vertices)

    def pick(self, keep: np.ndarray) -> "Shapes":
        """keep — маска объектов (N,)."""
        parts = keep[self.owner]
        used = parts[self.part]
        return Shapes(
            self.labels[keep],
            self.exact[keep],
            self.vertices[used],
            (np.cumsum(parts) - 1)[self.part[used]],
            (np.cumsum(keep) - 1)[self.owner[parts]],
        )

    def clipped(self, width: float, height: float) -> "Shapes":
        """Отсекает всё за пределами кадра, проходя по четырём его сторонам (Сазерленд — Ходжман)."""
        v, part = self.vertices, self.part
        for axis, sign, limit in ((0, 1, 0), (1, 1, 0), (0, -1, -width), (1, -1, -height)):
            depth = v[:, axis] * sign - limit  # отрицательна снаружи
            if (depth >= 0).all():
                continue
            following = np.arange(1, len(v) + 1)
            last = np.flatnonzero(np.diff(part, append=-1))
            following[last] = np.concatenate(([0], last[:-1] + 1))  # контур замкнут
            crossing = (depth >= 0) != (depth[following] >= 0)
            gap = depth - depth[following]
            t = np.divide(depth, gap, out=np.zeros_like(depth), where=crossing)
            points = np.stack((v, v + (v[following] - v) * t[:, None]), 1).reshape(-1, 2)
            used = np.stack((depth >= 0, crossing), 1).ravel()
            v, part = points[used], np.repeat(part, 2)[used]
        return dataclasses.replace(self, vertices=v, part=part)

    def boxes(self) -> np.ndarray:
        """Рамки объектов. Если от контуров ничего не осталось, рамка нулевая."""
        low = np.full((len(self), 2), np.inf, np.float32)
        high = np.full((len(self), 2), -np.inf, np.float32)
        index = self.owner[self.part]
        np.minimum.at(low, index, self.vertices)
        np.maximum.at(high, index, self.vertices)
        boxes = np.concatenate((low, high), 1)
        boxes[~np.isfinite(boxes).all(1)] = 0
        return boxes

    def contours(self, i: int) -> list[np.ndarray]:
        found = (self.vertices[self.part == k] for k in np.flatnonzero(self.owner == i))
        return [c for c in found if len(c)]  # контур за кадром пуст


class CocoAnnotations:
    """Разметка из файла COCO. Номера классов переводятся в 0..C-1 по возрастанию category_id."""

    def __init__(self, annotation_file: str | Path, image_root: str | Path):
        raw = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        categories = sorted(raw["categories"], key=lambda c: c["id"])
        self.category_ids = [c["id"] for c in categories]
        self.names = [c["name"] for c in categories]
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)
        images = sorted(raw["images"], key=lambda i: i["id"])
        self.image_ids = np.array([i["id"] for i in images], np.int64)
        self.files = np.array([i["file_name"] for i in images])
        self.sizes = np.array([(i["width"], i["height"]) for i in images], np.int32).reshape(-1, 2)

        number = {c: k for k, c in enumerate(self.category_ids)}
        position = {int(i): k for k, i in enumerate(self.image_ids)}
        objects, parts, polygons = [], [], []
        for a in raw["annotations"]:
            x, y, w, h = a["bbox"]
            if a.get("iscrowd") or w <= 0 or h <= 0:
                continue
            contours = a.get("segmentation")
            contours = [c for c in contours if len(c) >= 6] if isinstance(contours, list) else []
            objects.append((position[a["image_id"]], number[a["category_id"]], bool(contours)))
            for contour in contours or [(x, y, x + w, y, x + w, y + h, x, y + h)]:
                polygons.append(np.asarray(contour, np.float32).reshape(-1, 2))
                parts.append((objects[-1][0], len(objects) - 1, len(polygons[-1])))

        # сплошные массивы вместо списков: рабочие процессы загрузчика делят их память
        table = np.array(objects, np.int64).reshape(-1, 3)
        order = np.argsort(table[:, 0], kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        self.labels, self.exact = table[order, 1], table[order, 2].astype(bool)
        self.object_start = np.searchsorted(table[order, 0], np.arange(len(images) + 1))

        pieces = np.array(parts, np.int64).reshape(-1, 3)
        order = np.argsort(rank[pieces[:, 1]], kind="stable")
        self.owner = rank[pieces[order, 1]]
        self.part_start = np.searchsorted(pieces[order, 0], np.arange(len(images) + 1))
        self.vertices = np.concatenate([polygons[i] for i in order]) if polygons else np.zeros((0, 2), np.float32)
        self.vertex_start = np.concatenate(([0], np.cumsum(pieces[order, 2])))

    def __len__(self) -> int:
        return len(self.files)

    def image(self, i: int) -> np.ndarray:
        return read_image(self.image_root / str(self.files[i]))

    def shapes(self, i: int) -> Shapes:
        first, last = self.object_start[i : i + 2]
        part, part_end = self.part_start[i : i + 2]
        ends = self.vertex_start[part : part_end + 1]
        return Shapes(
            self.labels[first:last],
            self.exact[first:last],
            self.vertices[ends[0] : ends[-1]],
            np.repeat(np.arange(part_end - part), np.diff(ends)),
            self.owner[part:part_end] - first,
        )


def read_image(path: Path) -> np.ndarray:
    """BGR. Через буфер, а не cv2.imread: тот в Windows не открывает пути с кириллицей."""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"не удалось прочитать изображение {path}")
    return image


def fit(image: np.ndarray, size: int, stretch: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Масштабирует так, чтобы длинная сторона стала size, или растягивает до квадрата.

    Возвращает изображение и множители по x и y.
    """
    h, w = image.shape[:2]
    if stretch:
        # Pillow, в отличие от OpenCV, сглаживает при уменьшении; так же готовили данные авторы D-FINE
        resized = Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR)
        return np.array(resized), np.array((size / w, size / h), np.float32)
    ratio = size / max(h, w)
    new_w, new_h = min(math.ceil(w * ratio), size), min(math.ceil(h * ratio), size)
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return image, np.array((new_w / w, new_h / h), np.float32)


class TrainingSet(Dataset):
    """Изображения size x size с аугментациями и таблица (N, 5): класс и рамка в пикселях."""

    def __init__(self, annotations: CocoAnnotations, size: int = 640, augment: AugmentConfig = AugmentConfig(),
                 stretch: bool = False):  # fmt: skip
        self.annotations, self.size, self.augment, self.stretch = annotations, size, augment, stretch

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        a, size = self.augment, self.size
        rng = np.random.default_rng(int(torch.randint(2**62, ())))
        image, shapes, boxes = self._scene(i, rng)
        if rng.random() < a.mixup:
            other, more, more_boxes = self._scene(int(rng.integers(len(self))), rng)
            share = rng.beta(32, 32)
            image = cv2.addWeighted(image, share, other, 1 - share, 0)
            shapes, boxes = Shapes.join([shapes, more]), np.concatenate((boxes, more_boxes))

        image = _shift_colors(image, rng, a)
        if rng.random() < a.flip_vertical:
            image, boxes = image[::-1], boxes[:, [0, 3, 2, 1]] * (1, -1, 1, -1) + (0, size, 0, size)
        if rng.random() < a.flip_horizontal:
            image, boxes = image[:, ::-1], boxes[:, [2, 1, 0, 3]] * (-1, 1, -1, 1) + (size, 0, size, 0)
        if rng.random() >= a.swap_channels:
            image = image[..., ::-1]  # OpenCV читает BGR, сеть ждёт RGB
        table = np.concatenate((shapes.labels[:, None], boxes), 1).astype(np.float32)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(table)

    def _scene(self, i: int, rng: np.random.Generator) -> tuple[np.ndarray, Shapes, np.ndarray]:
        """Склейка или одиночное изображение после геометрических искажений."""
        a = self.augment
        if rng.random() < a.mosaic:
            image, shapes = self._mosaic([i, *rng.integers(len(self), size=3)], rng)
            if a.copy_paste:
                image, shapes = _copy_paste(image, shapes, a.copy_paste, rng)
        else:
            image, shapes = self._load(i)
        return _warp(image, shapes, self.size, a, rng)

    def _load(self, i: int) -> tuple[np.ndarray, Shapes]:
        image, ratio = fit(self.annotations.image(i), self.size, self.stretch)
        shapes = self.annotations.shapes(i)
        return image, shapes.moved(shapes.vertices * ratio)

    def _mosaic(self, indices: list[int], rng: np.random.Generator) -> tuple[np.ndarray, Shapes]:
        """Четыре изображения сходятся углами в случайной точке холста 2*size x 2*size."""
        size = self.size
        cx, cy = rng.integers(size // 2, size * 3 // 2, size=2)
        canvas = np.full((2 * size, 2 * size, 3), FILL, np.uint8)
        parts = []
        for k, i in enumerate(indices):
            image, shapes = self._load(int(i))
            h, w = image.shape[:2]
            left, top = cx - w * (k % 2 == 0), cy - h * (k < 2)
            x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + w, 2 * size), min(top + h, 2 * size)
            canvas[y1:y2, x1:x2] = image[y1 - top : y2 - top, x1 - left : x2 - left]
            parts.append(shapes.moved(shapes.vertices + np.array((left, top), np.float32)))
        return canvas, Shapes.join(parts).clipped(2 * size, 2 * size)


def _copy_paste(image, shapes: Shapes, share: float, rng) -> tuple[np.ndarray, Shapes]:
    """Вставляет зеркальные копии объектов туда, где они почти никого не закрывают (arXiv:2012.07177)."""
    if not len(shapes):
        return image, shapes
    width = image.shape[1]
    mirrored = shapes.moved(shapes.vertices * (-1, 1) + np.array((width, 0), np.float32))
    old, new = shapes.boxes(), mirrored.boxes()
    overlap = np.minimum(old[:, None, 2:], new[None, :, 2:]) - np.maximum(old[:, None, :2], new[None, :, :2])
    covered = overlap.clip(0).prod(-1) / ((old[:, 2:] - old[:, :2]).prod(-1)[:, None] + 1e-7)
    free = np.flatnonzero((covered < 0.3).all(0) & shapes.exact)
    chosen = rng.permutation(free)[: round(share * len(free))]
    if not len(chosen):
        return image, shapes
    mask = np.zeros(image.shape[:2], np.uint8)
    for i in chosen:
        for contour in mirrored.contours(i):
            cv2.fillPoly(mask, [contour.round().astype(np.int32)], 1)
    image = np.where(mask[..., None] == 1, image[:, ::-1], image)
    keep = np.zeros(len(shapes), bool)
    keep[chosen] = True
    return image, Shapes.join([shapes, mirrored.pick(keep)])


def _warp(image, shapes: Shapes, size: int, a: AugmentConfig, rng) -> tuple[np.ndarray, Shapes, np.ndarray]:
    """Случайный поворот, масштаб, сдвиг и перспектива; результат обрезается до size x size."""
    h, w = image.shape[:2]
    to_center = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    perspective = np.eye(3)
    perspective[2, :2] = rng.uniform(-a.perspective, a.perspective, 2)
    scale = rng.uniform(1 - a.scale, 1 + a.scale)
    rotate = np.eye(3)
    rotate[:2] = cv2.getRotationMatrix2D((0, 0), rng.uniform(-a.degrees, a.degrees), scale)
    shear = np.eye(3)
    shear[0, 1], shear[1, 0] = np.tan(np.radians(rng.uniform(-a.shear, a.shear, 2)))
    shift = np.eye(3)
    shift[:2, 2] = rng.uniform(0.5 - a.translate, 0.5 + a.translate, 2) * size
    matrix = shift @ shear @ rotate @ perspective @ to_center

    image = cv2.warpPerspective(image, matrix, (size, size), borderValue=(FILL, FILL, FILL))
    v = np.concatenate((shapes.vertices, np.ones((len(shapes.vertices), 1), np.float32)), 1) @ matrix.T
    moved = shapes.moved((v[:, :2] / v[:, 2:]).astype(np.float32)).clipped(size, size)
    boxes = moved.boxes()

    # Объект остаётся, если он не выродился в полоску и от него достаточно видно. По контуру хватает 1 %.
    # Если известна только рамка, нужно 10 %: в её краю самого объекта может и не быть.
    before = shapes.boxes()
    full = (before[:, 2:] - before[:, :2]).prod(1) * scale**2
    side = boxes[:, 2:] - boxes[:, :2]
    ratio = side.max(1, initial=0) / (side.min(1, initial=np.inf) + 1e-7)
    keep = (side > 2).all(1) & (side.prod(1) > np.where(shapes.exact, 0.01, 0.1) * full) & (ratio < 100)
    return image, moved.pick(keep), boxes[keep]


def _shift_colors(image: np.ndarray, rng, a: AugmentConfig) -> np.ndarray:
    if not (a.hue or a.saturation or a.value):
        return image
    gain = 1 + rng.uniform(-1, 1, 3) * (a.hue, a.saturation, a.value)
    levels = np.arange(256)
    tables = (
        ((levels * gain[0]) % 180).astype(np.uint8),
        np.clip(levels * gain[1], 0, 255).astype(np.uint8),
        np.clip(levels * gain[2], 0, 255).astype(np.uint8),
    )
    channels = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    return cv2.cvtColor(cv2.merge([cv2.LUT(c, t) for c, t in zip(channels, tables)]), cv2.COLOR_HSV2BGR)


def collate(samples: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    """Пакет изображений и общая таблица объектов с номером изображения в первом столбце."""
    images, tables = zip(*samples)
    numbered = [torch.cat((t.new_full((len(t), 1), k), t), 1) for k, t in enumerate(tables)]
    return torch.stack(images), torch.cat(numbered)
